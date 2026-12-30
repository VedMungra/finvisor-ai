"""Multi-Model LLM Configuration: task-based provider routing with automatic fallback."""
import os
import base64
import logging
import socket
import threading
import time
import warnings
from urllib.parse import urlparse

from prompts import fit

logger = logging.getLogger("LLMConfig")

# langchain-openai logs this for every structured reply. It is harmless.
warnings.filterwarnings("ignore", message="Pydantic serializer warnings")

ROLES = ("grader", "synthesis", "vision")

DEFAULT_CHAINS = {
    "grader": ["openai", "groq"],
    "synthesis": ["openai", "gemini"],
    "vision": ["openai", "gemini"],
}

KNOWN_PROVIDERS = ("openai", "gemini", "claude", "groq", "ollama")

VISION_CAPABLE_PROVIDERS = ("openai", "gemini", "claude", "ollama")

# API-key env vars per provider. Gemini accepts either name (the google-genai client itself
# checks both), so it gets a tuple; a provider is "configured" if any of its vars is non-empty.
PROVIDER_KEY_ENV = {
    "openai": ("OPENAI_API_KEY",),
    "gemini": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
    "claude": ("ANTHROPIC_API_KEY",),
    "groq": ("GROQ_API_KEY",),
    "ollama": (),  # local daemon, no key
}

OPENAI_NO_TEMPERATURE_PREFIXES = ("o1", "o3", "o4", "gpt-5")


def _openai_supports_temperature(model: str) -> bool:
    m = (model or "").strip().lower()
    return not m.startswith(OPENAI_NO_TEMPERATURE_PREFIXES)

# Bounded transient retry (see point 4 in the module docstring). One retry, short sleep.
_TRANSIENT_RETRIES = 1
_TRANSIENT_RETRY_SLEEP = 1.5

# Reachability probe for Ollama: short timeouts, result cached briefly so that /health and a
# burst of requests don't each pay for a connect.
_PROBE_TIMEOUT = 0.35
_TAGS_TIMEOUT = 0.8
_PROBE_TTL_SECONDS = 30.0

# Without a limit, a provider that accepts the connection and then stalls uses up the whole
# request before the next provider is tried.
try:
    LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "45"))
except ValueError:
    LLM_TIMEOUT_SECONDS = 45.0

# A healthy connection opens in well under a second. Waiting longer only delays the next provider.
CONNECT_TIMEOUT_SECONDS = 5
CONNECTION_ROUNDS = 3

# Groq's free plan rejects a request above 8,000 tokens. The tool descriptions take about 2,000.
MAX_REQUEST_CHARS = {"groq": int(os.getenv("GROQ_MAX_REQUEST_CHARS") or 18000)}


def _http_timeout():
    import httpx
    return httpx.Timeout(LLM_TIMEOUT_SECONDS, connect=CONNECT_TIMEOUT_SECONDS)


_client_lock = threading.RLock()
_text_llm_cache = {}
_vision_llm_cache = {}

_probe_lock = threading.RLock()
_ollama_probe = {
    "checked_at": 0.0, "ok": False, "detail": "not probed", "url": None, "models": None,
}

_log_once_lock = threading.RLock()
_logged_once = {}


def _log_once(key: str, message: str, level: int = logging.WARNING):
    """Logs `message` only when it differs from the last message logged under `key`."""
    with _log_once_lock:
        if _logged_once.get(key) == message:
            return
        _logged_once[key] = message
    logger.log(level, message)


# --- Provider chain resolution + validation ---

def _chain_env_var(role: str) -> str:
    return f"{role.upper()}_PROVIDERS"


def _validate_role(role: str) -> str:
    if not isinstance(role, str) or role.lower() not in ROLES:
        raise ValueError(
            f"Unknown LLM role {role!r}. Valid roles are: {', '.join(ROLES)}."
        )
    return role.lower()


def _get_role_provider_chain(role: str) -> list:
    """Returns the raw, *unvalidated* provider chain for a role (order preserved, duplicates
    removed). Kept as-is for backward compatibility -- validation happens in _resolve_chain()
    so that callers who just want to know 'what did the operator ask for' can still see typos
    rather than having them silently filtered out."""
    role = _validate_role(role)
    env_key = _chain_env_var(role)
    override = os.getenv(env_key)
    raw = None

    if override is not None:
        raw = [p.strip().lower() for p in override.split(",") if p.strip()]
    elif role == "vision" and (os.getenv("VISION_PROVIDER") or "").strip():
        # Backward compatibility with the old single-provider vars.
        raw = [os.getenv("VISION_PROVIDER").strip().lower()]
    elif role in ("grader", "synthesis") and (os.getenv("LLM_PROVIDER") or "").strip():
        raw = [os.getenv("LLM_PROVIDER").strip().lower()]

    if raw is None:
        raw = list(DEFAULT_CHAINS[role])

    seen = set()
    chain = []
    for p in raw:
        if p not in seen:
            seen.add(p)
            chain.append(p)
    return chain


def _chain_source(role: str) -> str:
    """Human-readable description of where a role's chain came from -- the first thing you
    want to know when the chain isn't what you expected."""
    role = _validate_role(role)
    env_key = _chain_env_var(role)
    if os.getenv(env_key) is not None:
        return f"env {env_key}"
    if role == "vision" and (os.getenv("VISION_PROVIDER") or "").strip():
        return "env VISION_PROVIDER (legacy)"
    if role in ("grader", "synthesis") and (os.getenv("LLM_PROVIDER") or "").strip():
        return "env LLM_PROVIDER (legacy)"
    return "built-in default"


def _resolve_chain(role: str) -> dict:
    """Splits a role's configured chain into what we can actually use and why the rest was
    dropped. Pure env/socket inspection -- no LLM API calls, so it is safe to call from
    /health as well as from the request path."""
    role = _validate_role(role)
    requested = _get_role_provider_chain(role)

    known, unknown = [], []
    for p in requested:
        (known if p in KNOWN_PROVIDERS else unknown).append(p)

    usable, unusable = [], {}
    for p in known:
        ok, reason = _provider_usable(p, role)
        if ok:
            usable.append(p)
        else:
            unusable[p] = reason

    return {
        "role": role,
        "source": _chain_source(role),
        "requested": requested,
        "unknown": unknown,
        "usable": usable,
        "unusable": unusable,
    }


# --- Usability checks -- "can this provider possibly work right now?", answered without ---

def _ollama_base_url() -> str:
    return os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")


def _fetch_ollama_tags(url: str):
    """Returns the list of locally pulled model names, or None if we couldn't find out."""
    import json
    import urllib.request

    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/api/tags", timeout=_TAGS_TIMEOUT) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = payload.get("models") or []
        names = [m.get("name") or m.get("model") for m in models if isinstance(m, dict)]
        return [n for n in names if n]
    except Exception as e:
        logger.debug(f"Could not read Ollama tag list from {url}: {type(e).__name__}: {e}")
        return None


def _probe_ollama(force: bool = False) -> tuple:
    """Cheap reachability check for the Ollama daemon. Returns (ok, detail)."""
    url = _ollama_base_url()
    now = time.monotonic()
    with _probe_lock:
        fresh = (
            not force
            and _ollama_probe["url"] == url
            and (now - _ollama_probe["checked_at"]) < _PROBE_TTL_SECONDS
        )
        if fresh:
            return _ollama_probe["ok"], _ollama_probe["detail"]

    parsed = urlparse(url if "://" in url else f"http://{url}")
    host = parsed.hostname or "localhost"
    port = parsed.port or (443 if parsed.scheme == "https" else 11434)

    models = None
    try:
        with socket.create_connection((host, port), timeout=_PROBE_TIMEOUT):
            ok, detail = True, f"reachable at {url}"
        models = _fetch_ollama_tags(url)
    except Exception as e:
        ok = False
        detail = (
            f"not reachable at {url} ({type(e).__name__}). Start it with `ollama serve` "
            f"(and `ollama pull {os.getenv('OLLAMA_MODEL', 'llama3.2')}`), point "
            f"OLLAMA_BASE_URL at a running instance, or drop 'ollama' from the chain."
        )

    _mark_ollama(ok, detail, models)
    return ok, detail


def _mark_ollama(ok: bool, detail: str, models=None):
    """Records the outcome of a probe *or* of a real call. A successful call is the strongest
    possible evidence that Ollama is up, and a connection error during a call is the strongest
    evidence it went away -- both should update the probe cache so the next request doesn't
    have to rediscover it."""
    with _probe_lock:
        _ollama_probe.update({
            "checked_at": time.monotonic(),
            "ok": ok,
            "detail": detail,
            "url": _ollama_base_url(),
            "models": models if models is not None else (_ollama_probe.get("models") if ok else None),
        })


def _ollama_models() -> list:
    with _probe_lock:
        return list(_ollama_probe.get("models") or [])


def _ollama_has_model(wanted: str) -> bool:
    """Tag names carry a `:tag` suffix (`llava` is stored as `llava:latest`), so a configured
    name without a colon matches any tag of that model. Unknown tag list -> assume present."""
    with _probe_lock:
        models = _ollama_probe.get("models")
    if models is None:
        return True
    wanted = (wanted or "").strip()
    if not wanted:
        return True
    for name in models:
        if name == wanted:
            return True
        if ":" not in wanted and name.split(":", 1)[0] == wanted:
            return True
    return False


def _provider_usable(provider: str, role: str = None) -> tuple:
    """Returns (usable, reason_if_not). Never raises, never calls a hosted LLM API."""
    try:
        if provider not in KNOWN_PROVIDERS:
            return False, (
                f"unknown provider name (valid: {', '.join(KNOWN_PROVIDERS)})"
            )

        if role == "vision" and provider not in VISION_CAPABLE_PROVIDERS:
            return False, (
                f"'{provider}' has no vision-capable model in this app -- remove it from "
                f"VISION_PROVIDERS (usable vision providers: "
                f"{', '.join(VISION_CAPABLE_PROVIDERS)})"
            )

        if provider == "ollama":
            ok, detail = _probe_ollama()
            if not ok:
                return False, f"Ollama {detail}"
            if role is not None:
                wanted = (
                    os.getenv("OLLAMA_VISION_MODEL", "llava") if role == "vision"
                    else os.getenv("OLLAMA_MODEL", "llama3.2")
                )
                if not _ollama_has_model(wanted):
                    available = _ollama_models()
                    return False, (
                        f"Ollama is running at {_ollama_base_url()} but model '{wanted}' is "
                        f"not pulled. Run `ollama pull {wanted}`, or point "
                        f"{'OLLAMA_VISION_MODEL' if role == 'vision' else 'OLLAMA_MODEL'} at "
                        f"one you have ({', '.join(available) if available else 'none pulled'})."
                    )
            return True, None

        key_vars = PROVIDER_KEY_ENV.get(provider, ())
        if key_vars and not any((os.getenv(v) or "").strip() for v in key_vars):
            return False, (
                f"no API key -- set {' or '.join(key_vars)} in backend/.env"
            )
        return True, None
    except Exception as e:  # defensive: usability checks must never break a request
        logger.debug(f"usability check for '{provider}' raised {type(e).__name__}: {e}")
        return True, None


# --- Error classification -- log wording *and* retry policy. Getting "which provider failed and ---

def _classify_error(e: Exception) -> str:
    """Rough classification used for log wording and for deciding whether a retry could
    possibly help. Fallback to the next provider happens on ANY error regardless of this."""
    msg = f"{type(e).__name__}: {e}".lower()

    # Connection problems first: a refused/unreachable endpoint often *also* mentions the
    # URL, model name or a numeric code that would otherwise match a later rule.
    if any(k in msg for k in (
        "connection refused", "econnrefused", "connect call failed", "failed to establish",
        "max retries exceeded", "name or service not known", "nodename nor servname",
        "getaddrinfo", "connectionerror", "connecterror", "network is unreachable",
    )):
        return "connection / provider unreachable"
    if any(k in msg for k in (
        "401", "403", "unauthenticated", "unauthorized", "permission denied",
        "api key", "api_key", "authentication", "invalid_api_key", "credential",
    )):
        return "auth / API key"
    if any(k in msg for k in (
        "429", "rate limit", "rate_limit", "resource_exhausted", "quota", "too many requests",
    )):
        return "rate limit / quota"
    if any(k in msg for k in (
        "overloaded", "529", "503", "502", "504", "service unavailable", "unavailable",
        "internal server error", "try again later",
    )):
        return "provider overloaded"
    if any(k in msg for k in ("timeout", "timed out", "deadline exceeded")):
        return "timeout"
    if any(k in msg for k in ("model not found", "not found, try pulling", "404", "no such model")):
        return "model not found / not pulled"
    if any(k in msg for k in (
        "400", "invalid_request", "unsupported", "does not support", "not supported",
        "validationerror", "schema",
    )):
        return "bad request / unsupported feature"
    return "error"


# A dropped connection to a hosted provider is worth one more try. Ollama is local, so there a
# failed connection means it isn't running.
_TRANSIENT_KINDS = ("provider overloaded", "timeout", "connection / provider unreachable")


def _is_transient(e: Exception, provider: str) -> bool:
    kind = _classify_error(e)
    if provider == "ollama" and kind.startswith("connection"):
        return False
    return kind in _TRANSIENT_KINDS


def _failure_hint(provider: str, kind: str) -> str:
    """The 'so what do I do about it' half of an error message."""
    if kind == "auth / API key":
        keys = PROVIDER_KEY_ENV.get(provider, ())
        if keys:
            return f"Check {' / '.join(keys)} in backend/.env."
        return "Check the provider credentials."
    if kind == "rate limit / quota":
        return (
            f"'{provider}' is out of quota for now -- add another provider to this chain so "
            f"the next request can fall over instead of failing."
        )
    if kind == "connection / provider unreachable":
        if provider == "ollama":
            return f"Is `ollama serve` running at {_ollama_base_url()}?"
        return "Check network egress from this host."
    if kind == "model not found / not pulled":
        if provider == "ollama":
            return (
                f"Run `ollama pull {os.getenv('OLLAMA_MODEL', 'llama3.2')}` "
                f"(vision: `ollama pull {os.getenv('OLLAMA_VISION_MODEL', 'llava')}`)."
            )
        if provider == "openai":
            return (
                "Check OPENAI_MODEL / OPENAI_GRADER_MODEL / OPENAI_SYNTHESIS_MODEL / "
                "OPENAI_VISION_MODEL in backend/.env. Note that access to a given model also "
                "depends on the account tier -- `curl https://api.openai.com/v1/models -H "
                "\"Authorization: Bearer $OPENAI_API_KEY\"` lists what this key can actually use."
            )
        return "Check the *_MODEL env var for this provider -- the model name looks wrong."
    if kind == "bad request / unsupported feature" and provider == "openai":
        return (
            "If this names `temperature`, the configured model is a reasoning-family model; "
            "add its prefix to OPENAI_NO_TEMPERATURE_PREFIXES in llm_config.py."
        )
    if kind == "provider overloaded":
        return "Transient on the provider side; retried once already."
    return ""


# --- Per-provider client construction. Cached per (provider, model, base_url) rather than per ---

def _role_model(provider: str, role: str, default_env: str, fallback: str) -> str:
    """Resolves the model id for a (provider, role) pair."""
    role_specific = os.getenv(f"{provider.upper()}_{role.upper()}_MODEL", "").strip()
    if role_specific:
        return role_specific
    return os.getenv(default_env, "").strip() or fallback


def _text_llm_spec(provider: str, role: str = "synthesis") -> dict:
    if provider == "openai":
        default = "gpt-4.1-mini" if role == "grader" else "gpt-4.1"
        spec = {
            "provider": "openai",
            "model": _role_model("openai", role, "OPENAI_MODEL", default),
        }
        base_url = (os.getenv("OPENAI_BASE_URL") or "").strip()
        if base_url:
            spec["base_url"] = base_url
        return spec
    if provider == "gemini":
        return {"provider": "gemini", "model": _role_model("gemini", role, "GEMINI_MODEL", "gemini-flash-latest")}
    if provider == "claude":
        return {"provider": "claude", "model": _role_model("anthropic", role, "ANTHROPIC_MODEL", "claude-sonnet-4-6")}
    if provider == "groq":
        return {"provider": "groq", "model": _role_model("groq", role, "GROQ_MODEL", "openai/gpt-oss-120b")}
    if provider == "ollama":
        return {
            "provider": "ollama",
            "model": _role_model("ollama", role, "OLLAMA_MODEL", "llama3.2"),
            "base_url": _ollama_base_url(),
        }
    raise ValueError(
        f"Unknown provider '{provider}'. Expected one of: {', '.join(KNOWN_PROVIDERS)}."
    )


def _vision_llm_spec(provider: str) -> dict:
    if provider == "openai":
        spec = {
            "provider": "openai",
            "model": os.getenv("OPENAI_VISION_MODEL", "").strip()
            or os.getenv("OPENAI_MODEL", "").strip()
            or "gpt-4.1",
        }
        base_url = (os.getenv("OPENAI_BASE_URL") or "").strip()
        if base_url:
            spec["base_url"] = base_url
        return spec
    if provider == "gemini":
        return {"provider": "gemini", "model": os.getenv("GEMINI_VISION_MODEL", "gemini-flash-latest")}
    if provider == "claude":
        return {"provider": "claude", "model": os.getenv("ANTHROPIC_VISION_MODEL", "claude-sonnet-4-6")}
    if provider == "ollama":
        return {
            "provider": "ollama",
            "model": os.getenv("OLLAMA_VISION_MODEL", "llava"),
            "base_url": _ollama_base_url(),
        }
    raise ValueError(
        f"Unknown vision provider '{provider}'. Expected one of: "
        f"{', '.join(VISION_CAPABLE_PROVIDERS)} (Groq has no vision model)."
    )


def _build_openai_llm(spec: dict):
    """Shared by the text and vision paths -- OpenAI's chat models are multimodal, so there is
    no separate vision client to build."""
    from langchain_openai import ChatOpenAI

    kwargs = {"model": spec["model"], "max_retries": 0, "timeout": _http_timeout()}
    if _openai_supports_temperature(spec["model"]):
        kwargs["temperature"] = 0
    else:
        logger.info(
            f"Omitting temperature for OpenAI model '{spec['model']}' "
            f"(reasoning-family models reject it)."
        )
    if spec.get("base_url"):
        kwargs["base_url"] = spec["base_url"]
    return ChatOpenAI(**kwargs)


def _build_text_llm(spec: dict):
    provider = spec["provider"]
    # max_retries=0 everywhere is deliberate -- see point 4 of the module docstring. We want
    # to fall over to the next provider fast, not sit inside one client's backoff.
    if provider == "openai":
        return _build_openai_llm(spec)
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=spec["model"], temperature=0, max_retries=0, timeout=LLM_TIMEOUT_SECONDS
        )
    if provider == "claude":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=spec["model"], temperature=0, max_retries=0, timeout=LLM_TIMEOUT_SECONDS
        )
    if provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(
            model=spec["model"], temperature=0, max_retries=0, timeout=_http_timeout()
        )
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=spec["model"], base_url=spec["base_url"], temperature=0, max_retries=0
        )
    raise ValueError(
        f"Unknown provider '{provider}'. Expected one of: {', '.join(KNOWN_PROVIDERS)}."
    )


def _build_vision_llm(spec: dict):
    provider = spec["provider"]
    if provider == "openai":
        return _build_openai_llm(spec)
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=spec["model"], temperature=0, max_retries=0, timeout=LLM_TIMEOUT_SECONDS
        )
    if provider == "claude":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=spec["model"], temperature=0, max_retries=0, timeout=LLM_TIMEOUT_SECONDS
        )
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=spec["model"], base_url=spec["base_url"], temperature=0, max_retries=0
        )
    raise ValueError(
        f"Unknown vision provider '{provider}'. Expected one of: "
        f"{', '.join(VISION_CAPABLE_PROVIDERS)} (Groq has no vision model)."
    )


def _spec_key(spec: dict) -> tuple:
    return tuple(sorted(spec.items()))


def _get_cached(cache: dict, spec: dict, builder, provider: str, label: str):
    """Double-checked, lock-guarded cache."""
    key = _spec_key(spec)
    with _client_lock:
        client = cache.get(key)
        if client is not None:
            return client
    # Construct outside the lock: client construction can do file/env/network setup and we
    # don't want to serialise every other thread behind a slow provider SDK import.
    logger.info(f"Constructing {label} LLM client for provider '{provider}' (model={spec.get('model')})")
    client = builder(spec)
    with _client_lock:
        return cache.setdefault(key, client)


def _get_cached_text_llm(provider: str, role: str = "synthesis"):
    return _get_cached(
        _text_llm_cache, _text_llm_spec(provider, role), _build_text_llm, provider, "text"
    )


def _get_cached_vision_llm(provider: str):
    return _get_cached(_vision_llm_cache, _vision_llm_spec(provider), _build_vision_llm, provider, "vision")


def _evict_client(provider: str, vision: bool):
    """Drops a cached client so the next request builds a fresh one."""
    cache = _vision_llm_cache if vision else _text_llm_cache
    with _client_lock:
        for key in [k for k in cache if ("provider", provider) in k]:
            cache.pop(key, None)


def reset_llm_clients():
    """Clears every cached client and the Ollama probe. Safe to call at any time; the next
    call rebuilds. Exposed for tests and for an operator-triggered 'reload config' path."""
    with _client_lock:
        _text_llm_cache.clear()
        _vision_llm_cache.clear()
    with _probe_lock:
        _ollama_probe.update(
            {"checked_at": 0.0, "ok": False, "detail": "not probed", "url": None, "models": None}
        )
    with _log_once_lock:
        _logged_once.clear()
    logger.info("LLM client caches cleared.")


# --- The chain runner: shared by the text roles and by vision so that chain validation, provider ---

class LLMChainError(RuntimeError):
    """Raised when a role's whole provider chain is unusable or every provider failed."""

    def __init__(self, message: str, is_config_error: bool = False):
        super().__init__(message)
        self.connection_dropped = False
        self.is_config_error = is_config_error


def _unusable_chain_error(plan: dict) -> LLMChainError:
    """Builds the error we raise instead of `raise last_error` when nothing ever ran."""
    role = plan["role"]
    env_var = _chain_env_var(role)
    lines = []

    if not plan["requested"]:
        lines.append(
            f"No providers configured for the '{role}' role: {env_var} resolved to an empty "
            f"chain (source: {plan['source']})."
        )
    else:
        lines.append(
            f"No usable providers for the '{role}' role. Configured chain "
            f"{plan['requested']} (source: {plan['source']})."
        )
    if plan["unknown"]:
        lines.append(
            f"Unrecognised provider name(s): {plan['unknown']} -- looks like a typo. "
            f"Valid names: {', '.join(KNOWN_PROVIDERS)}."
        )
    for provider, reason in plan["unusable"].items():
        lines.append(f"  - {provider}: {reason}")

    alternatives = [
        p for p in KNOWN_PROVIDERS
        if p not in plan["requested"] and _provider_usable(p, role)[0]
    ]
    if alternatives:
        lines.append(
            f"Currently usable alternative(s): {', '.join(alternatives)}. "
            f"Set {env_var}={','.join(alternatives)} in backend/.env to use them."
        )
    else:
        lines.append(
            f"No other provider is usable either. Set an API key (GOOGLE_API_KEY, "
            f"GROQ_API_KEY or ANTHROPIC_API_KEY) and put that provider in {env_var}."
        )
    return LLMChainError(" ".join(lines), is_config_error=True)


def _plan_chain(role: str) -> dict:
    """Resolves + validates a role's chain, raising an actionable error rather than letting
    an empty loop fall through to `raise last_error` (which would be `raise None`)."""
    plan = _resolve_chain(role)

    if plan["unknown"]:
        _log_once(
            f"unknown:{role}",
            f"[{role}] ignoring unrecognised provider name(s) {plan['unknown']} in "
            f"{_chain_env_var(role)} -- valid names are {', '.join(KNOWN_PROVIDERS)}. "
            f"Continuing with {plan['usable'] or 'nothing'}.",
        )
    for provider, reason in plan["unusable"].items():
        _log_once(
            f"unusable:{role}:{provider}",
            f"[{role}] skipping provider '{provider}': {reason}",
        )

    if not plan["usable"]:
        raise _unusable_chain_error(plan)
    return plan


def _connection_dropped(e: Exception) -> bool:
    """Whether the request never reached the provider, so that trying again may simply work."""
    while e is not None:
        if type(e).__name__ in ("ConnectTimeout", "ConnectError", "ConnectionResetError"):
            return True
        e = e.__cause__ or e.__context__
    return False


def _run_chain(role: str, attempt, vision: bool = False):
    """Runs `attempt(provider)` on each provider in turn. On a poor connection every provider can
    fail within seconds, and the next attempt often gets through, so then it goes round again."""
    for rounds_left in reversed(range(CONNECTION_ROUNDS)):
        try:
            return _run_chain_once(role, attempt, vision)
        except LLMChainError as e:
            if not (e.connection_dropped and rounds_left):
                raise
            logger.warning(f"[{role}] The internet connection dropped. Trying every provider again.")
            time.sleep(1)


def _run_chain_once(role: str, attempt, vision: bool = False):
    plan = _plan_chain(role)
    usable = plan["usable"]
    last_error = None
    last_provider = None
    dropped = False

    for index, provider in enumerate(usable):
        is_last = index == len(usable) - 1
        attempts_left = 1 + (_TRANSIENT_RETRIES if is_last else 0)
        tries = 0
        while tries < attempts_left:
            tries += 1
            try:
                result = attempt(provider)
                if provider == "ollama":
                    _mark_ollama(True, f"reachable at {_ollama_base_url()}")
                return result
            except Exception as e:
                kind = _classify_error(e)
                hint = _failure_hint(provider, kind)
                dropped = dropped or (provider != "ollama" and _connection_dropped(e))

                if kind == "connection / provider unreachable":
                    _evict_client(provider, vision)
                    if provider == "ollama":
                        _mark_ollama(False, f"not reachable at {_ollama_base_url()} ({type(e).__name__})")
                elif kind == "auth / API key":
                    _evict_client(provider, vision)

                if tries < attempts_left and _is_transient(e, provider):
                    logger.warning(
                        f"[{role}] provider '{provider}' failed ({kind}): {e} -- last provider "
                        f"in the chain, retrying once in {_TRANSIENT_RETRY_SLEEP}s."
                    )
                    time.sleep(_TRANSIENT_RETRY_SLEEP)
                    continue

                next_step = (
                    f"Trying next provider ({usable[index + 1]})..." if not is_last
                    else "No more providers in chain."
                )
                logger.warning(
                    f"[{role}] provider '{provider}' failed ({kind}): {e}. "
                    f"{hint + ' ' if hint else ''}{next_step}"
                )
                last_error = e
                last_provider = provider
                break

    detail = f"{_classify_error(last_error)}: {last_error}" if last_error else "unknown"
    error = LLMChainError(
        f"All providers failed for the '{role}' role. Chain tried: {usable} "
        f"(source: {plan['source']}). Last failure was '{last_provider}' -- {detail}. "
        f"{_failure_hint(last_provider, _classify_error(last_error)) if last_error else ''}"
    )
    error.connection_dropped = dropped
    raise error from last_error


# --- Response normalisation. Chat models return .content as either a plain string or a list of ---

def content_to_text(response) -> str:
    """Best-effort extraction of plain text from a chat-model response. Never raises."""
    try:
        if response is None:
            return ""
        if isinstance(response, str):
            return response
        content = getattr(response, "content", response)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict):
                    if block.get("type") in (None, "text") and isinstance(block.get("text"), str):
                        parts.append(block["text"])
                    elif isinstance(block.get("text"), str):
                        parts.append(block["text"])
                else:
                    text = getattr(block, "text", None)
                    if isinstance(text, str):
                        parts.append(text)
            return "\n".join(p for p in parts if p)
        return str(content)
    except Exception:
        return str(response)


# --- Structured output. This is the fiddliest part of multi-provider routing: .with_structured_ ---

def _is_pydantic_model(schema) -> bool:
    try:
        from pydantic import BaseModel
        return isinstance(schema, type) and issubclass(schema, BaseModel)
    except Exception:
        return False


def _schema_fields(schema) -> dict:
    """{field_name: description} for a pydantic schema, used to build the plain-text prompt."""
    try:
        json_schema = schema.model_json_schema()
        return {
            name: (spec.get("description") or spec.get("title") or name)
            for name, spec in (json_schema.get("properties") or {}).items()
        }
    except Exception:
        return {}


def _extract_json_object(text: str):
    """Pulls the first balanced {...} out of a model response, tolerating markdown fences and
    the "Sure! Here's the JSON:" preamble small models love to emit."""
    import json

    if not text:
        return None
    cleaned = text.strip()
    if "```" in cleaned:
        chunks = cleaned.split("```")
        for chunk in chunks:
            candidate = chunk.strip()
            if candidate.lower().startswith("json"):
                candidate = candidate[4:].strip()
            if candidate.startswith("{"):
                cleaned = candidate
                break

    start = cleaned.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(cleaned)):
        ch = cleaned[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(cleaned[start:i + 1])
                except Exception:
                    return None
    return None


def _coerce_to_schema(schema, text: str):
    """Last-resort parse of a plain-text response into the requested schema."""
    import re

    if not _is_pydantic_model(schema):
        parsed = _extract_json_object(text)
        if parsed is not None:
            return parsed
        raise LLMChainError(
            f"Could not coerce plain-text response into the requested schema. "
            f"Response began: {text[:200]!r}"
        )

    parsed = _extract_json_object(text)
    if isinstance(parsed, dict):
        try:
            return schema.model_validate(parsed)
        except Exception:
            pass  # fall through to the scraping strategies

    fields = _schema_fields(schema)
    values = {}
    for name in fields:
        match = re.search(rf"[\"']?{re.escape(name)}[\"']?\s*[:=]\s*[\"']?([^\"'\n,}}]+)", text, re.I)
        if match:
            values[name] = match.group(1).strip()
    if values:
        try:
            return schema.model_validate(values)
        except Exception:
            pass

    if len(fields) == 1:
        name = next(iter(fields))
        bare = text.strip().strip("`\"' .")
        # Prefer an explicit yes/no token when the field is a binary score: models frequently
        # answer "Yes, the document is relevant." rather than the bare token.
        lowered = bare.lower()
        token = None
        if re.search(r"\byes\b", lowered):
            token = "yes"
        elif re.search(r"\bno\b", lowered):
            token = "no"
        for candidate in ([token] if token else []) + [bare, bare.split("\n")[0].strip()]:
            if not candidate:
                continue
            try:
                return schema.model_validate({name: candidate})
            except Exception:
                continue

    raise LLMChainError(
        f"Could not coerce plain-text response into {getattr(schema, '__name__', schema)}. "
        f"Response began: {text[:200]!r}"
    )


def _structured_output_prompt(schema, prompt):
    """Appends explicit JSON instructions to the original prompt for the degraded path."""
    fields = _schema_fields(schema)
    if fields:
        example = ", ".join(f'"{name}": "<{desc}>"' for name, desc in fields.items())
        instruction = (
            "\n\nRespond with ONLY a single JSON object and nothing else -- no prose, no "
            "markdown code fences, no explanation. Use exactly this shape:\n"
            "{" + example + "}"
        )
    else:
        instruction = "\n\nRespond with ONLY a single JSON object and nothing else."

    if isinstance(prompt, str):
        return prompt + instruction
    if isinstance(prompt, list):
        from langchain_core.messages import HumanMessage
        return list(prompt) + [HumanMessage(content=instruction.strip())]
    return prompt


class _StructuredFallbackLLM:
    """`.with_structured_output(schema).invoke(prompt)` with two layers of degradation."""

    def __init__(self, parent, schema):
        self._parent = parent
        self._schema = schema

    def _native(self, llm, prompt):
        result = llm.with_structured_output(self._schema).invoke(prompt)
        if result is None:
            raise LLMChainError("structured output returned None (model produced no parseable object)")
        if _is_pydantic_model(self._schema) and not isinstance(result, self._schema):
            if isinstance(result, dict):
                return self._schema.model_validate(result)
            raise LLMChainError(
                f"structured output returned {type(result).__name__}, expected "
                f"{getattr(self._schema, '__name__', self._schema)}"
            )
        return result

    def invoke(self, prompt):
        role = self._parent.role
        try:
            return _run_chain(role, lambda p: self._native(_get_cached_text_llm(p, role), prompt))
        except LLMChainError as chain_error:
            if getattr(chain_error, "is_config_error", False):
                raise
            logger.warning(
                f"[{role}] native structured output unavailable across the whole chain "
                f"({chain_error}). Degrading to plain-text JSON prompt."
            )

        text_prompt = _structured_output_prompt(self._schema, prompt)
        response = _run_chain(role, lambda p: _get_cached_text_llm(p, role).invoke(text_prompt))
        return _coerce_to_schema(self._schema, content_to_text(response))


class _BoundFallbackLLM:
    def __init__(self, parent, tools):
        self._parent = parent
        self._tools = tools

    def invoke(self, messages):
        role = self._parent.role
        return _run_chain(
            role,
            lambda p: _get_cached_text_llm(p, role).bind_tools(self._tools).invoke(fit(messages, MAX_REQUEST_CHARS.get(p))),
        )


class FallbackLLM:
    """Tries each provider in a role's chain in order, falling back to the next on any
    error. Exposes the same .invoke() / .with_structured_output() / .bind_tools() surface
    the underlying LangChain chat models do, so call sites don't need to change."""

    def __init__(self, role: str):
        self.role = _validate_role(role)

    def _provider_chain(self):
        return _get_role_provider_chain(self.role)

    def _call_with_fallback(self, fn):
        """Kept as a public-ish hook (it was part of this class's shape before the hardening
        pass); all the logic now lives in _run_chain so text and vision can't diverge."""
        return _run_chain(self.role, lambda provider: fn(_get_cached_text_llm(provider, self.role)))

    def invoke(self, *args, **kwargs):
        return self._call_with_fallback(lambda llm: llm.invoke(*args, **kwargs))

    def with_structured_output(self, schema):
        return _StructuredFallbackLLM(self, schema)

    def bind_tools(self, tools):
        return _BoundFallbackLLM(self, tools)


def get_llm_for_role(role: str) -> FallbackLLM:
    """Returns a FallbackLLM for the given role ("grader", "synthesis" or "vision"), which tries
    each provider in that role's chain in order and falls back automatically on error.
    Construction is lazy and network-free: nothing is validated or connected until a call is
    actually made, so importing this module never blocks server startup."""
    return FallbackLLM(role)


def get_llm() -> FallbackLLM:
    """Backward-compatible alias: returns the 'synthesis' role's FallbackLLM. Used by
    call sites (e.g. the retriever's unused llm parameter, /suggest_questions) that predate
    the grader/synthesis split and don't need the distinction."""
    return get_llm_for_role("synthesis")


# --- Vision: message-format differences between providers are handled here so vision_tool.py ---

def _build_vision_message(provider: str, prompt_text: str, b64_image: str):
    """Builds the provider-appropriate multimodal HumanMessage."""
    from langchain_core.messages import HumanMessage

    if provider == "claude":
        image_block = {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": b64_image},
        }
    else:
        image_block = {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{b64_image}"},
        }

    return HumanMessage(content=[{"type": "text", "text": prompt_text}, image_block])


def invoke_vision_with_fallback(png_bytes: bytes, prompt_text: str):
    """Sends a rendered page image + question to the vision provider chain, trying each in order and
    falling back automatically on error (rate limit, quota, auth, etc.). Returns (response_text,
    provider_name_that_succeeded)."""
    if not png_bytes:
        raise LLMChainError("No image bytes supplied to the vision provider chain.")

    b64_image = base64.b64encode(png_bytes).decode("utf-8")

    def attempt(provider):
        llm = _get_cached_vision_llm(provider)
        message = _build_vision_message(provider, prompt_text, b64_image)
        logger.info(
            f"[vision] sending {len(png_bytes) / 1024:.0f}KB page image to provider: {provider}"
        )
        response = llm.invoke([message])
        text = content_to_text(response)
        if not text.strip():
            # An empty body is a failure, not an answer -- fall through to the next provider
            # rather than handing the agent a blank "analysis".
            raise LLMChainError(f"provider '{provider}' returned an empty response")
        return text, provider

    return _run_chain("vision", attempt, vision=True)


# --- Operational visibility ---

def get_provider_status() -> dict:
    """Reports, per role, which providers are configured and which are actually usable right now.
    Surfaced by /health."""
    try:
        providers = {}
        for provider in KNOWN_PROVIDERS:
            key_vars = PROVIDER_KEY_ENV.get(provider, ())
            configured = (
                any((os.getenv(v) or "").strip() for v in key_vars) if key_vars else True
            )
            usable, reason = _provider_usable(provider)
            entry = {
                "configured": bool(configured),
                "usable": bool(usable),
                "key_env": list(key_vars),
            }
            if reason:
                entry["reason"] = reason
            if provider == "ollama":
                entry["base_url"] = _ollama_base_url()
                entry["models_pulled"] = _ollama_models()
                entry["text_model"] = os.getenv("OLLAMA_MODEL", "llama3.2")
                entry["vision_model"] = os.getenv("OLLAMA_VISION_MODEL", "llava")
            providers[provider] = entry

        roles = {}
        all_ok = True
        for role in ROLES:
            try:
                plan = _resolve_chain(role)
            except Exception as e:
                roles[role] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
                all_ok = False
                continue
            ok = bool(plan["usable"])
            all_ok = all_ok and ok
            roles[role] = {
                "ok": ok,
                "source": plan["source"],
                "configured": plan["requested"],
                "usable": plan["usable"],
                "active": plan["usable"][0] if plan["usable"] else None,
                "unusable": plan["unusable"],
                "unknown": plan["unknown"],
                "env_var": _chain_env_var(role),
            }
            if not ok:
                roles[role]["hint"] = str(_unusable_chain_error(plan))

        return {"ok": all_ok, "roles": roles, "providers": providers}
    except Exception as e:  # pragma: no cover -- last-resort guard, must never propagate
        logger.error(f"get_provider_status() failed unexpectedly: {e}", exc_info=True)
        return {"ok": False, "error": f"{type(e).__name__}: {e}", "roles": {}, "providers": {}}
