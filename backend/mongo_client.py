"""Shared MongoDB connection."""
import os
import time
import threading
import logging
from pymongo import MongoClient
from pymongo.errors import PyMongoError

logger = logging.getLogger("MongoClient")

MONGODB_URI = os.getenv("MONGODB_URI") or "mongodb://localhost:27017"
MONGODB_DB_NAME = os.getenv("MONGODB_DB_NAME") or "finvisor"

MAX_CONNECT_RETRIES = 2
RETRY_DELAY_SECONDS = 1
# Ceiling on any single backoff delay, so the total is bounded and predictable.
RETRY_DELAY_CAP_SECONDS = 6
SERVER_SELECTION_TIMEOUT_MS = 5000

_client = None
_db = None
_connect_lock = threading.Lock()


def _retry_delay(attempt: int) -> float:
    """Exponential backoff for `attempt` (1-based), capped at RETRY_DELAY_CAP_SECONDS."""
    return min(RETRY_DELAY_SECONDS * (2 ** (attempt - 1)), RETRY_DELAY_CAP_SECONDS)


def _worst_case_wait_seconds() -> float:
    """Total time the retry loop can burn before raising: every server selection timeout plus
    every backoff sleep. Logged on the first failure so the delay is never a mystery."""
    timeouts = MAX_CONNECT_RETRIES * (SERVER_SELECTION_TIMEOUT_MS / 1000.0)
    sleeps = sum(_retry_delay(a) for a in range(1, MAX_CONNECT_RETRIES))
    return timeouts + sleeps


def _safe_uri(uri: str) -> str:
    """Strips any user:password@ prefix so a connection string never reaches the logs."""
    return uri.split("@")[-1] if "@" in uri else uri


def get_db():
    """Returns the shared MongoDB Database handle, connecting lazily on first use, with
    retry-with-backoff on transient connection failures (see module docstring)."""
    global _client, _db

    if _db is not None:
        return _db

    with _connect_lock:
        # Re-check inside the lock: another thread may have connected while this one waited.
        if _db is not None:
            return _db

        uri = os.getenv("MONGODB_URI") or MONGODB_URI
        db_name = os.getenv("MONGODB_DB_NAME") or MONGODB_DB_NAME

        last_error = None
        for attempt in range(1, MAX_CONNECT_RETRIES + 1):
            client = None
            try:
                client = MongoClient(uri, serverSelectionTimeoutMS=SERVER_SELECTION_TIMEOUT_MS)
                client.admin.command("ping")

                _client = client
                _db = _client[db_name]
                logger.info(f"Connected to MongoDB database '{db_name}' at {_safe_uri(uri)}")
                return _db

            except PyMongoError as e:
                last_error = e
                # Close the half-built client instead of leaking its connection pool and
                # background monitor threads on every failed attempt.
                if client is not None:
                    try:
                        client.close()
                    except Exception:
                        pass

                if attempt == 1:
                    logger.warning(
                        f"MongoDB at {_safe_uri(uri)} did not respond. Retrying up to "
                        f"{MAX_CONNECT_RETRIES} times; worst case this takes "
                        f"~{_worst_case_wait_seconds():.0f}s before failing."
                    )

                if attempt < MAX_CONNECT_RETRIES:
                    delay = _retry_delay(attempt)
                    logger.warning(
                        f"MongoDB connection attempt {attempt}/{MAX_CONNECT_RETRIES} failed: "
                        f"{e}. Retrying in {delay}s..."
                    )
                    time.sleep(delay)
                else:
                    logger.warning(
                        f"MongoDB connection attempt {attempt}/{MAX_CONNECT_RETRIES} failed: {e}."
                    )

        logger.error(
            f"MongoDB connection to {_safe_uri(uri)} failed after {MAX_CONNECT_RETRIES} attempts."
        )
        if last_error is not None:
            raise last_error
        # Defensive: only reachable if MAX_CONNECT_RETRIES were ever configured <= 0, in which
        # case the loop never runs and there is no underlying error to re-raise.
        raise RuntimeError(
            f"Failed to connect to MongoDB (MAX_CONNECT_RETRIES={MAX_CONNECT_RETRIES})"
        )
