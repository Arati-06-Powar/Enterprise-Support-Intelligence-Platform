"""In-process sliding-window rate limiter (use Redis in multi-worker production)."""

import math
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass


@dataclass(frozen=True)
class RateLimitResult:
    """Outcome of a sliding-window rate-limit check."""

    allowed: bool
    retry_after_seconds: int
    remaining: int


class InMemoryRateLimiter:
    """Thread-safe sliding-window rate limiter for single-process deployments.

    Production note: replace this in-process store with a shared Redis sliding
    window (e.g. sorted sets or Lua script) when running multiple Uvicorn/Gunicorn workers.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: dict[str, deque[float]] = defaultdict(deque)

    def _prune(self, bucket_key: str, window_seconds: int, now: float) -> deque[float]:
        q = self._events[bucket_key]
        cutoff = now - window_seconds
        while q and q[0] <= cutoff:
            q.popleft()
        return q

    def check_and_consume(
        self, *, bucket: str, key: str, limit: int, window_seconds: int
    ) -> RateLimitResult:
        """Record a request attempt and return whether it is within the allowed limit."""
        if limit <= 0 or window_seconds <= 0:
            return RateLimitResult(allowed=True, retry_after_seconds=0, remaining=limit)

        now = time.monotonic()
        bucket_key = f"{bucket}:{key}"
        with self._lock:
            q = self._prune(bucket_key, window_seconds, now)
            if len(q) >= limit:
                retry_after = max(1, math.ceil((q[0] + window_seconds) - now))
                return RateLimitResult(
                    allowed=False, retry_after_seconds=retry_after, remaining=0
                )
            q.append(now)
            return RateLimitResult(
                allowed=True, retry_after_seconds=0, remaining=max(0, limit - len(q))
            )

    def check_only(
        self, *, bucket: str, key: str, limit: int, window_seconds: int
    ) -> RateLimitResult:
        """Check current count without consuming a slot (used before login verification)."""
        if limit <= 0 or window_seconds <= 0:
            return RateLimitResult(allowed=True, retry_after_seconds=0, remaining=limit)

        now = time.monotonic()
        bucket_key = f"{bucket}:{key}"
        with self._lock:
            q = self._prune(bucket_key, window_seconds, now)
            if len(q) >= limit:
                retry_after = max(1, math.ceil((q[0] + window_seconds) - now))
                return RateLimitResult(
                    allowed=False, retry_after_seconds=retry_after, remaining=0
                )
            return RateLimitResult(
                allowed=True, retry_after_seconds=0, remaining=max(0, limit - len(q))
            )

    def record_event(self, *, bucket: str, key: str, window_seconds: int) -> None:
        """Record an event timestamp (used for failed login brute-force tracking)."""
        now = time.monotonic()
        bucket_key = f"{bucket}:{key}"
        with self._lock:
            q = self._prune(bucket_key, window_seconds, now)
            q.append(now)

    def reset_key(self, *, bucket: str, key: str) -> None:
        """Clear tracked timestamps for a key (e.g., after successful login)."""
        bucket_key = f"{bucket}:{key}"
        with self._lock:
            self._events.pop(bucket_key, None)

    def clear_all(self) -> None:
        """Reset all tracked rate-limit windows (for automated tests)."""
        with self._lock:
            self._events.clear()


rate_limiter = InMemoryRateLimiter()
