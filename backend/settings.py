"""Settings read from the environment. A malformed number is logged and replaced by its default,
so a typo can't stop the server from starting."""
import logging
import os

logger = logging.getLogger("Settings")


def int_env(name: str, default: int) -> int:
    return int(float_env(name, default))


def float_env(name: str, default: float) -> float:
    raw = (os.getenv(name) or "").strip()
    try:
        return float(raw) if raw else default
    except ValueError:
        logger.warning(f"{name}={raw!r} is not a number; using {default}.")
        return default


# Slightly under the page's own limit, so that the server's explanation arrives first.
CHAT_TIMEOUT_SECONDS = float_env("CHAT_TIMEOUT_SECONDS", 180)
SUGGEST_TIMEOUT_SECONDS = float_env("SUGGEST_TIMEOUT_SECONDS", 90)
API_WORKER_THREADS = max(1, int_env("API_WORKER_THREADS", 8))
MAX_UPLOAD_MB = int_env("MAX_UPLOAD_MB", 25)
