"""Shared by the route modules: running slow work with a deadline, and turning failures into useful
HTTP errors."""
import logging
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from typing import Any, Callable

from fastapi import HTTPException
from pymongo.errors import PyMongoError

import retriever
from rate_limit import RateLimiter
from settings import API_WORKER_THREADS, int_env

logger = logging.getLogger("API")

# Each question costs several model calls on your API keys, so cap what one account can spend.
chat_limit = RateLimiter(int_env("CHAT_PER_MINUTE", 15), 60, "questions")
upload_limit = RateLimiter(int_env("UPLOADS_PER_HOUR", 30), 3600, "uploads")

# Separate from FastAPI's own threads, so that stuck model calls can't block other requests.
executor = ThreadPoolExecutor(max_workers=API_WORKER_THREADS, thread_name_prefix="finvisor-work")


def run_with_timeout(fn: Callable[[], Any], timeout: float, what: str) -> Any:
    """Runs a blocking callable with a wall-clock deadline, raising a 504 when it expires."""
    future = executor.submit(fn)
    try:
        return future.result(timeout=timeout)
    except FutureTimeoutError:
        future.cancel()
        logger.error(f"{what} exceeded its {timeout:g}s timeout.")
        raise HTTPException(
            status_code=504,
            detail=f"{what} took longer than {timeout:g} seconds. Please try again, "
                   f"or simplify the request.",
        )


def dependency_error(exc: Exception, what: str) -> HTTPException:
    """Maps an exception from a downstream dependency onto a status code the frontend can reason
    about."""
    message = str(exc)
    lowered = message.lower()

    if isinstance(exc, PyMongoError):
        return HTTPException(
            status_code=503,
            detail=f"{what}: MongoDB is unavailable. Check MONGODB_URI and that the "
                   f"database is running.",
        )
    if any(token in lowered for token in ("429", "quota", "rate limit", "resource_exhausted")):
        return HTTPException(
            status_code=503,
            detail=f"{what}: every configured AI provider is currently rate-limited or out "
                   f"of quota. Please try again shortly.",
        )
    if any(token in lowered for token in ("api key", "api_key", "401", "403", "authentication",
                                          "unauthorized", "permission_denied")):
        return HTTPException(
            status_code=503,
            detail=f"{what}: no AI provider accepted the request (missing or invalid API "
                   f"key). Check the *_API_KEY variables in your .env.",
        )
    if any(token in lowered for token in ("connection refused", "connect call failed",
                                          "name or service not known", "timed out",
                                          "temporarily unavailable", "503", "overloaded")):
        return HTTPException(
            status_code=503,
            detail=f"{what}: an upstream dependency is unreachable. Please try again shortly.",
        )

    # Genuinely unexpected: keep the original message (truncated) because this is a
    # self-hosted developer tool and losing the error text makes debugging much harder.
    return HTTPException(status_code=500, detail=f"{what}: {message[:500]}")


def search_index():
    """Returns the shared retriever, translating construction failures into a 503."""
    try:
        return retriever.get_retriever_instance()
    except Exception as e:
        logger.error(f"Vector store unavailable: {e}", exc_info=True)
        raise HTTPException(
            status_code=503,
            detail=f"The vector store (ChromaDB) is unavailable: {str(e)[:300]}",
        )
