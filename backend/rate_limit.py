"""Small in-memory rate limiter.

State lives in this process, which matches the single-worker deployment. Running several
workers would need a shared store such as Redis.
"""
import math
import threading
import time
from collections import deque

from fastapi import HTTPException


class RateLimiter:
    """Allows `limit` hits per `window_seconds` for each key."""

    def __init__(self, limit: int, window_seconds: float, what: str):
        self.limit = limit
        self.window = window_seconds
        self.what = what
        self._hits: dict[str, deque] = {}
        self._lock = threading.Lock()

    def _recent(self, key: str, now: float) -> deque:
        hits = self._hits.setdefault(key, deque())
        while hits and now - hits[0] >= self.window:
            hits.popleft()
        return hits

    def check(self, key: str) -> None:
        """Raises 429 if `key` has used up its allowance. Does not count as a hit."""
        now = time.monotonic()
        with self._lock:
            hits = self._recent(key, now)
            if len(hits) >= self.limit:
                wait = max(1, math.ceil(self.window - (now - hits[0])))
                raise HTTPException(
                    status_code=429,
                    detail=f"Too many {self.what}. Try again in {wait} seconds.",
                    headers={"Retry-After": str(wait)},
                )
            if not hits:
                self._hits.pop(key, None)

    def hit(self, key: str) -> None:
        now = time.monotonic()
        with self._lock:
            self._recent(key, now).append(now)
            if len(self._hits) > 10_000:
                for k in [k for k, h in self._hits.items() if now - h[-1] >= self.window]:
                    del self._hits[k]

    def spend(self, key: str) -> None:
        """check() and hit() in one step."""
        self.check(key)
        self.hit(key)

    def reset(self, key: str) -> None:
        with self._lock:
            self._hits.pop(key, None)
