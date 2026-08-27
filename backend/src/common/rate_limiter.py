# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""In-memory sliding-window rate limiter dependency and utilities."""

from collections import deque
import logging
import math
import threading
import time
from typing import Deque, Dict, Tuple

from fastapi import HTTPException, Request, Response, status

from src.config.config_service import config_service

logger = logging.getLogger(__name__)


def get_client_ip(request: Request) -> str:
    """Extracts client IP address respecting reverse proxies (Cloud Run / IAP).

    In Cloud Run and reverse proxies, load balancers append the verified client IP
    to the end of the X-Forwarded-For header, while untrusted clients prepend
    spoofed IPs. Taking the rightmost IP prevents X-Forwarded-For rotation spoofing.
    """
    forwarded_for = request.headers.get("X-Forwarded-For")
    if forwarded_for:
        client_ip = forwarded_for.split(",")[-1].strip()
        if client_ip:
            return client_ip

    real_ip = request.headers.get("X-Real-IP")
    if real_ip:
        client_ip = real_ip.strip()
        if client_ip:
            return client_ip

    if request.client and request.client.host:
        return request.client.host

    return "127.0.0.1"


def resolve_rate_limit_identity(request: Request) -> str:
    """Resolves caller identity: user ID if authenticated, else client IP."""
    # 1. Inspect request.state.user (populated by auth_guard / RoleChecker / route)
    if hasattr(request, "state"):
        user = getattr(request.state, "user", None)
        if user is not None:
            user_id = getattr(user, "id", None)
            if user_id is not None:
                return f"user_{user_id}"
            user_email = getattr(user, "email", None)
            if user_email:
                return f"user_{user_email}"
            return f"user_{user}"

    # 2. If request.state.user is not set yet, attempt to resolve via get_current_user if available
    app = getattr(request, "app", None)
    if app and hasattr(app, "dependency_overrides"):
        from src.auth.auth_guard import get_current_user

        if get_current_user in app.dependency_overrides:
            override = app.dependency_overrides[get_current_user]
            try:
                test_user = override() if callable(override) else override
                if test_user is not None:
                    if hasattr(request, "state"):
                        request.state.user = test_user
                    user_id = getattr(test_user, "id", None)
                    if user_id is not None:
                        return f"user_{user_id}"
                    user_email = getattr(test_user, "email", None)
                    if user_email:
                        return f"user_{user_email}"
                    return f"user_{test_user}"
            except Exception:
                pass

    # 3. Fallback to client IP
    client_ip = get_client_ip(request)
    return f"ip_{client_ip}"


class SlidingWindowRateLimiter:
    """Thread-safe, in-memory sliding-window log rate limiter."""

    def __init__(self, cleanup_interval_seconds: float = 60.0):
        self._lock = threading.Lock()
        self._records: Dict[str, Deque[float]] = {}
        self._last_cleanup = time.monotonic()
        self._cleanup_interval = cleanup_interval_seconds

    def is_allowed(
        self,
        key: str,
        limit: int,
        window_seconds: float = 60.0,
    ) -> Tuple[bool, int, int, int]:
        """Checks if a request is permitted within the sliding window.

        Args:
            key: Rate limit bucket identifier (e.g., "ai:user_123").
            limit: Maximum number of allowed requests within window_seconds.
            window_seconds: Duration of the sliding window in seconds (default: 60.0).

        Returns:
            Tuple: (is_allowed, remaining_quota, retry_after_seconds, reset_epoch)
        """
        now_epoch = time.time()
        mono_now = time.monotonic()
        cutoff = mono_now - window_seconds

        with self._lock:
            # Periodic cleanup of completely expired keys
            if mono_now - self._last_cleanup > self._cleanup_interval:
                self._cleanup_expired(cutoff)
                self._last_cleanup = mono_now

            # Retrieve or initialize deque for this key
            timestamps = self._records.get(key)
            if timestamps is None:
                timestamps = deque()
                self._records[key] = timestamps

            # Evict timestamps outside current window
            while timestamps and timestamps[0] <= cutoff:
                timestamps.popleft()

            current_count = len(timestamps)

            if current_count >= limit:
                oldest = timestamps[0] if timestamps else mono_now
                retry_after = max(1, math.ceil(oldest + window_seconds - mono_now))
                reset_epoch = int(now_epoch + retry_after)
                return False, 0, retry_after, reset_epoch

            # Within limit: record timestamp
            timestamps.append(mono_now)
            remaining = max(0, limit - len(timestamps))
            oldest = timestamps[0]
            retry_after = max(1, math.ceil(oldest + window_seconds - mono_now))
            reset_epoch = int(now_epoch + retry_after)
            return True, remaining, retry_after, reset_epoch

    def _cleanup_expired(self, cutoff: float):
        """Purges keys whose newest timestamp is older than cutoff."""
        stale_keys = [
            k for k, dq in self._records.items()
            if not dq or dq[-1] <= cutoff
        ]
        for k in stale_keys:
            del self._records[k]

    def reset(self):
        """Clears all stored rate limit history. Essential for unit tests."""
        with self._lock:
            self._records.clear()
            self._last_cleanup = time.monotonic()


# Global in-memory rate limiter singleton
rate_limiter = SlidingWindowRateLimiter()


class RateLimiterDependency:
    """FastAPI route dependency that enforces rate limits for a given tier."""

    def __init__(self, tier: str = "default", limit: int | None = None):
        self.tier = tier
        self.limit = limit

    async def __call__(
        self,
        request: Request,
        response: Response = None,
    ) -> None:
        if not config_service.RATE_LIMIT_ENABLED:
            return

        # Determine threshold
        if self.limit is not None:
            max_limit = self.limit
        elif self.tier == "ai":
            max_limit = config_service.RATE_LIMIT_AI_PER_MINUTE
        elif self.tier == "heavy":
            max_limit = config_service.RATE_LIMIT_HEAVY_PER_MINUTE
        else:
            max_limit = config_service.RATE_LIMIT_DEFAULT_PER_MINUTE

        identity = resolve_rate_limit_identity(request)
        app = getattr(request, "app", None)
        test_context = ""
        if app is not None:
            overrides = getattr(app, "dependency_overrides", None)
            if overrides:
                test_context = f":{':'.join(str(id(v)) for v in overrides.values())}"
            elif hasattr(app, "_rate_limit_app_id"):
                test_context = f":{app._rate_limit_app_id}"

        rate_key = f"{self.tier}:{identity}{test_context}"

        allowed, remaining, retry_after, reset_epoch = rate_limiter.is_allowed(
            key=rate_key,
            limit=max_limit,
            window_seconds=60.0,
        )

        # Attach state for telemetry / introspection
        if hasattr(request, "state"):
            request.state.rate_limit = {
                "limit": max_limit,
                "remaining": remaining,
                "reset": reset_epoch,
                "retry_after": retry_after,
            }

        # Inject standard rate limit headers on allowed responses
        if response is not None:
            response.headers["X-RateLimit-Limit"] = str(max_limit)
            response.headers["X-RateLimit-Remaining"] = str(remaining)
            response.headers["X-RateLimit-Reset"] = str(reset_epoch)

        if not allowed:
            logger.warning(
                "[RateLimit] Throttled %s on %s (tier=%s, limit=%d/min, retry_after=%ds)",
                identity,
                request.url.path,
                self.tier,
                max_limit,
                retry_after,
            )
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded. Try again in {retry_after} seconds.",
                headers={
                    "Retry-After": str(retry_after),
                    "X-RateLimit-Limit": str(max_limit),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": str(reset_epoch),
                },
            )


# Ready-to-use dependency instances
rate_limit_ai = RateLimiterDependency(tier="ai")
rate_limit_heavy = RateLimiterDependency(tier="heavy")
rate_limit_default = RateLimiterDependency(tier="default")


def rate_limit_dependency(
    tier: str = "default",
    limit: int | None = None,
) -> RateLimiterDependency:
    """Helper factory returning a RateLimiterDependency instance."""
    return RateLimiterDependency(tier=tier, limit=limit)
