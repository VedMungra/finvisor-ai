"""The Finvisor API: startup, cross-origin rules, error handling and health checks. The endpoints
are in chat_routes, document_routes, user_routes and auth_routes."""
import logging
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv

load_dotenv()

LOG_LEVEL = (os.getenv("LOG_LEVEL") or "INFO").strip().upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
# Both log a line per request at INFO, which buries everything else.
logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("API")

from fastapi import Depends, FastAPI, HTTPException, Request  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from pymongo.errors import PyMongoError  # noqa: E402

import auth_routes  # noqa: E402
import chat_routes  # noqa: E402
import db  # noqa: E402
import document_routes  # noqa: E402
import retriever  # noqa: E402
import user_routes  # noqa: E402
from auth import get_current_user  # noqa: E402
from web import executor  # noqa: E402

# Vite's dev server. Browsers treat these two spellings as different origins.
DEFAULT_CORS_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"
HEALTH_PROBE_TIMEOUT_MS = 1500


def _resolve_cors_config() -> tuple:
    """Reads the comma-separated CORS_ORIGINS variable and returns (origins, allow_credentials)."""
    raw = os.getenv("CORS_ORIGINS")
    if raw is None or not raw.strip():
        raw = DEFAULT_CORS_ORIGINS

    # Browsers send Origin without a trailing slash, so normalise to avoid the classic
    # "http://localhost:5173/" entry that silently matches nothing.
    origins = [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]
    if not origins:
        origins = [o.strip() for o in DEFAULT_CORS_ORIGINS.split(",")]

    if "*" in origins:
        return ["*"], False
    return origins, True


CORS_ORIGINS, CORS_ALLOW_CREDENTIALS = _resolve_cors_config()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup is intentionally *best-effort*."""
    logger.info(
        f"CORS allowed origins: {CORS_ORIGINS} (credentials={'on' if CORS_ALLOW_CREDENTIALS else 'off'})"
    )

    if _mongodb_status() == "up":
        try:
            db.init_db()
        except Exception as e:
            logger.warning(
                f"MongoDB index setup failed at startup ({e}). Continuing without it -- "
                f"document metadata, feedback and file storage will return 503 until "
                f"MongoDB recovers."
            )
    else:
        logger.warning(
            "MongoDB is not reachable at startup. Continuing anyway: chat and retrieval "
            "only need ChromaDB. Endpoints backed by MongoDB (/feedback, /documents/stats, "
            "PDF storage, chart images) will return 503 until it recovers."
        )

    logger.info("Finvisor API ready.")
    yield

    # Nothing here owns an event loop or a socket; the executor is the only resource worth
    # draining, and only so in-flight blocking work isn't killed mid-write to MongoDB.
    executor.shutdown(wait=False, cancel_futures=True)
    logger.info("Finvisor API shutting down.")


app = FastAPI(title="Finvisor API", lifespan=lifespan)
app.include_router(auth_routes.router, prefix="/auth")
app.include_router(chat_routes.router)
app.include_router(document_routes.router)
app.include_router(user_routes.router)


@app.middleware("http")
async def error_trap(request: Request, call_next):
    """Converts any unhandled exception into the same {"detail": ...} JSON shape FastAPI
    already uses for HTTPException, while logging the full traceback server-side."""
    try:
        return await call_next(request)
    except HTTPException as exc:
        # Should already have been handled further in; converting here as well guarantees
        # the response shape no matter where it was raised from.
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail},
            headers=getattr(exc, "headers", None),
        )
    except Exception as exc:
        logger.error(
            f"Unhandled error on {request.method} {request.url.path}: {exc}", exc_info=True
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error. Check the backend logs for details."},
        )


app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=CORS_ALLOW_CREDENTIALS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(PyMongoError)
async def database_error_handler(request: Request, exc: PyMongoError):
    """Covers endpoints that don't handle a database outage themselves, such as login."""
    logger.error(f"Database error on {request.method} {request.url.path}: {exc}")
    return JSONResponse(
        status_code=503,
        content={"detail": "The database is unavailable right now. Please try again shortly."},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """Backstop for anything raised outside the error_trap middleware (e.g. inside another
    middleware). Same clean JSON contract, same server-side traceback."""
    logger.error(
        f"Unhandled error on {request.method} {request.url.path}: {exc}", exc_info=exc
    )
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Check the backend logs for details."},
    )


# --- Health ---

_health_probe_client = None


def _mongodb_status() -> str:
    """Returns "up"/"down" for MongoDB without ever raising and without borrowing mongo_client.py's
    retrying connection (which can block for several seconds by design)."""
    global _health_probe_client
    try:
        if _health_probe_client is None:
            from pymongo import MongoClient
            uri = os.getenv("MONGODB_URI") or "mongodb://localhost:27017"
            _health_probe_client = MongoClient(
                uri,
                serverSelectionTimeoutMS=HEALTH_PROBE_TIMEOUT_MS,
                connectTimeoutMS=HEALTH_PROBE_TIMEOUT_MS,
                socketTimeoutMS=HEALTH_PROBE_TIMEOUT_MS,
                appname="finvisor-healthcheck",
            )
        _health_probe_client.admin.command("ping")
        return "up"
    except Exception as e:
        logger.debug(f"MongoDB health probe failed: {e}")
        return "down"


def _chroma_status() -> str:
    """Returns "up"/"down" for the vector store without loading any models."""
    try:
        instance = retriever._retriever_instance
        if instance is not None:
            instance.vectorstore.get(limit=1, include=[])
            return "up"

        candidates = [
            os.path.abspath("./chroma_db"),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db"),
        ]
        for path in candidates:
            if os.path.isdir(path) and os.access(path, os.R_OK):
                return "up"
        return "down"
    except Exception as e:
        logger.debug(f"ChromaDB health probe failed: {e}")
        return "down"


@app.get("/health")
def health():
    """Liveness/readiness probe for container orchestrators, uptime monitors and the developer who
    just wants to know which dependency is broken."""
    return {
        "status": "ok",
        "mongodb": _mongodb_status(),
        "chroma": _chroma_status(),
        "providers": {"ok": bool(_provider_status().get("ok"))},
    }


def _provider_status() -> dict:
    try:
        from llm_config import get_provider_status
        return get_provider_status()
    except Exception as e:  # pragma: no cover - defensive; get_provider_status never raises
        logger.debug(f"Provider status probe failed: {e}")
        return {"ok": False, "error": "unavailable"}


@app.get("/health/providers")
def health_providers(user: dict = Depends(get_current_user)):
    """Which model provider serves each role, and why any was skipped. Needs a login because it
    describes the server's configuration."""
    return _provider_status()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
