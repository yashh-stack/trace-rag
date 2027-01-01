import time
from collections import OrderedDict, deque
from dataclasses import dataclass

from app.core.config import settings
from app.core.errors import RateLimitError


class InMemoryRateLimiter:
    def __init__(self, max_keys: int = 10_000):
        self._max_keys = max(1, max_keys)
        self._requests: OrderedDict[str, deque[float]] = OrderedDict()
        self._last_prune = time.monotonic()

    def _prune_expired(self, now: float, window_start: float) -> None:
        expired_keys = []
        for key, bucket in self._requests.items():
            while bucket and bucket[0] < window_start:
                bucket.popleft()
            if not bucket:
                expired_keys.append(key)
        for key in expired_keys:
            del self._requests[key]
        self._last_prune = now

    def check(self, key: str) -> None:
        if not settings.rate_limit_enabled:
            return

        now = time.monotonic()
        window_seconds = settings.rate_limit_window_seconds
        window_start = now - window_seconds

        if now - self._last_prune >= window_seconds:
            self._prune_expired(now, window_start)

        bucket = self._requests.get(key)
        if bucket is not None:
            while bucket and bucket[0] < window_start:
                bucket.popleft()
            self._requests.move_to_end(key)
        else:
            if len(self._requests) >= self._max_keys:
                self._prune_expired(now, window_start)
                while len(self._requests) >= self._max_keys:
                    self._requests.popitem(last=False)
            bucket = deque()
            self._requests[key] = bucket

        if len(bucket) >= settings.rate_limit_requests:
            raise RateLimitError("Rate limit exceeded")

        bucket.append(now)


@dataclass
class RedisRateLimiter:
    redis_url: str

    def __post_init__(self) -> None:
        import redis

        self.client = redis.Redis.from_url(self.redis_url, decode_responses=True)
        self.client.ping()

    def check(self, key: str) -> None:
        if not settings.rate_limit_enabled:
            return
        redis_key = f"rate-limit:{key}"
        count = self.client.incr(redis_key)
        if count == 1:
            self.client.expire(redis_key, settings.rate_limit_window_seconds)
        if count > settings.rate_limit_requests:
            raise RateLimitError("Rate limit exceeded")


def build_rate_limiter():
    if settings.rate_limit_backend == "redis":
        return RedisRateLimiter(settings.redis_url or "")
    return InMemoryRateLimiter()


rate_limiter = build_rate_limiter()
