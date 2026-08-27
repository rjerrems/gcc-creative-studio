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
"""Comprehensive unit tests for in-memory sliding-window rate limiter."""

import time
from unittest.mock import MagicMock

from fastapi import HTTPException, Request, Response, status
import pytest

from src.common.rate_limiter import (
    RateLimiterDependency,
    SlidingWindowRateLimiter,
    get_client_ip,
    rate_limit_ai,
    rate_limit_default,
    rate_limit_dependency,
    rate_limit_heavy,
    rate_limiter,
    resolve_rate_limit_identity,
)
from src.config.config_service import config_service


@pytest.fixture(autouse=True)
def reset_global_rate_limiter():
    """Reset rate limiter state before and after each test."""
    rate_limiter.reset()
    yield
    rate_limiter.reset()


# ==============================================================================
# 1. SlidingWindowRateLimiter Unit Tests
# ==============================================================================
def test_rate_limiter_allows_requests_under_threshold():
    limiter = SlidingWindowRateLimiter()
    key = "test:user_1"
    limit = 5

    for i in range(limit):
        allowed, remaining, retry_after, reset_epoch = limiter.is_allowed(
            key, limit=limit, window_seconds=60.0
        )
        assert allowed is True
        assert remaining == limit - (i + 1)
        assert retry_after > 0
        assert reset_epoch > int(time.time())


def test_rate_limiter_throttles_exceeding_request():
    limiter = SlidingWindowRateLimiter()
    key = "test:user_2"
    limit = 3

    # First 3 allowed
    for _ in range(limit):
        allowed, _, _, _ = limiter.is_allowed(key, limit=limit, window_seconds=60.0)
        assert allowed is True

    # 4th request throttled
    allowed, remaining, retry_after, reset_epoch = limiter.is_allowed(
        key, limit=limit, window_seconds=60.0
    )
    assert allowed is False
    assert remaining == 0
    assert 1 <= retry_after <= 60
    assert reset_epoch >= int(time.time()) + retry_after


def test_rate_limiter_sliding_window_eviction(monkeypatch):
    limiter = SlidingWindowRateLimiter()
    key = "test:user_3"
    limit = 2

    current_mono = 1000.0
    monkeypatch.setattr(time, "monotonic", lambda: current_mono)

    # Exhaust quota at t = 1000.0
    allowed1, _, _, _ = limiter.is_allowed(key, limit=limit, window_seconds=60.0)
    allowed2, _, _, _ = limiter.is_allowed(key, limit=limit, window_seconds=60.0)
    assert allowed1 is True
    assert allowed2 is True

    # Immediate next request rejected
    allowed3, _, retry_after, _ = limiter.is_allowed(key, limit=limit, window_seconds=60.0)
    assert allowed3 is False
    assert retry_after == 60

    # Advance time by 61 seconds
    current_mono = 1061.0
    allowed4, remaining, _, _ = limiter.is_allowed(key, limit=limit, window_seconds=60.0)
    assert allowed4 is True
    assert remaining == 1


def test_rate_limiter_reset_clears_history():
    limiter = SlidingWindowRateLimiter()
    key = "test:user_4"
    limit = 2

    limiter.is_allowed(key, limit=limit, window_seconds=60.0)
    limiter.is_allowed(key, limit=limit, window_seconds=60.0)
    assert limiter.is_allowed(key, limit=limit, window_seconds=60.0)[0] is False

    limiter.reset()

    # Quota should be fresh
    allowed, remaining, _, _ = limiter.is_allowed(key, limit=limit, window_seconds=60.0)
    assert allowed is True
    assert remaining == 1


def test_rate_limiter_isolated_keys():
    limiter = SlidingWindowRateLimiter()
    limit = 2

    # Exhaust quota for user A
    assert limiter.is_allowed("ai:user_A", limit=limit)[0] is True
    assert limiter.is_allowed("ai:user_A", limit=limit)[0] is True
    assert limiter.is_allowed("ai:user_A", limit=limit)[0] is False

    # User B should be unaffected
    assert limiter.is_allowed("ai:user_B", limit=limit)[0] is True
    assert limiter.is_allowed("ai:user_B", limit=limit)[0] is True

    # Different tier for user A should be unaffected
    assert limiter.is_allowed("heavy:user_A", limit=limit)[0] is True


def test_rate_limiter_cleanup_expired(monkeypatch):
    current_mono = 100.0
    monkeypatch.setattr(time, "monotonic", lambda: current_mono)

    limiter = SlidingWindowRateLimiter(cleanup_interval_seconds=10.0)
    key = "test:user_stale"

    limiter.is_allowed(key, limit=5, window_seconds=60.0)
    assert key in limiter._records

    # Fast forward past window and cleanup interval
    current_mono = 200.0
    # Next check triggers _cleanup_expired
    limiter.is_allowed("test:user_fresh", limit=5, window_seconds=60.0)
    assert key not in limiter._records


# ==============================================================================
# 2. Identity Resolution & Client IP Extraction Tests
# ==============================================================================
def test_get_client_ip_x_forwarded_for():
    request = MagicMock(spec=Request)
    request.headers = {"X-Forwarded-For": "203.0.113.195, 70.41.3.18, 150.172.238.178"}
    assert get_client_ip(request) == "150.172.238.178"


def test_get_client_ip_spoofed_x_forwarded_for_prevents_bypass():
    """Confirms that prepending spoofed IPs in X-Forwarded-For does not change the resolved client IP."""
    request = MagicMock(spec=Request)
    request.headers = {"X-Forwarded-For": "spoofed.ip.1, spoofed.ip.2, 198.51.100.44"}
    assert get_client_ip(request) == "198.51.100.44"


def test_get_client_ip_x_real_ip():
    request = MagicMock(spec=Request)
    request.headers = {"X-Real-IP": "198.51.100.22"}
    assert get_client_ip(request) == "198.51.100.22"


def test_get_client_ip_client_host_fallback():
    request = MagicMock(spec=Request)
    request.headers = {}
    request.client.host = "192.168.1.50"
    assert get_client_ip(request) == "192.168.1.50"


def test_get_client_ip_none_fallback():
    request = MagicMock(spec=Request)
    request.headers = {}
    request.client = None
    assert get_client_ip(request) == "127.0.0.1"


def test_resolve_identity_from_request_state_user_id():
    request = MagicMock(spec=Request)
    user_mock = MagicMock()
    user_mock.id = 42
    request.state.user = user_mock
    identity = resolve_rate_limit_identity(request)
    assert identity == "user_42"


def test_resolve_identity_from_request_state_user_email():
    request = MagicMock(spec=Request)
    user_mock = MagicMock()
    user_mock.id = None
    user_mock.email = "designer@theiconic.com.au"
    request.state.user = user_mock
    identity = resolve_rate_limit_identity(request)
    assert identity == "user_designer@theiconic.com.au"


def test_resolve_identity_from_dependency_overrides():
    from src.auth.auth_guard import get_current_user

    request = MagicMock(spec=Request)
    del request.state.user

    user_mock = MagicMock()
    user_mock.id = 99
    user_mock.email = "override@theiconic.com.au"

    request.app.dependency_overrides = {get_current_user: lambda: user_mock}
    identity = resolve_rate_limit_identity(request)
    assert identity == "user_99"
    assert request.state.user == user_mock


def test_role_checker_populates_request_state_user():
    from src.auth.auth_guard import RoleChecker
    from src.users.user_model import UserModel, UserRoleEnum

    user = UserModel(id=55, email="role_user@theiconic.com.au", roles=[UserRoleEnum.USER], name="Role User")
    request = MagicMock(spec=Request)
    request.state.user = None

    checker = RoleChecker(allowed_roles=[UserRoleEnum.USER])
    checker(request=request, user=user)

    assert request.state.user == user
    assert resolve_rate_limit_identity(request) == "user_55"


def test_resolve_identity_fallback_to_ip():
    request = MagicMock(spec=Request)
    del request.state.user
    request.app.dependency_overrides = {}
    request.headers = {"X-Forwarded-For": "10.0.0.1"}
    identity = resolve_rate_limit_identity(request)
    assert identity == "ip_10.0.0.1"


# ==============================================================================
# 3. RateLimiterDependency Tests
# ==============================================================================
@pytest.mark.anyio
async def test_rate_limiter_dependency_allows_within_quota():
    dep = RateLimiterDependency(tier="test", limit=5)
    request = MagicMock(spec=Request)
    request.state.user = MagicMock(id=101)
    response = Response()

    await dep(request, response)
    assert response.headers["X-RateLimit-Limit"] == "5"
    assert response.headers["X-RateLimit-Remaining"] == "4"
    assert "X-RateLimit-Reset" in response.headers
    assert request.state.rate_limit["remaining"] == 4


@pytest.mark.anyio
async def test_rate_limiter_dependency_raises_429_with_headers():
    dep = RateLimiterDependency(tier="test", limit=2)
    request = MagicMock(spec=Request)
    request.state.user = MagicMock(id=102)
    request.url.path = "/api/test/expensive"
    response = Response()

    # Request 1 & 2 allowed
    await dep(request, response)
    await dep(request, response)

    # Request 3 must raise HTTP 429
    with pytest.raises(HTTPException) as exc_info:
        await dep(request, response)

    exc = exc_info.value
    assert exc.status_code == status.HTTP_429_TOO_MANY_REQUESTS
    assert "Rate limit exceeded" in exc.detail
    assert "Retry-After" in exc.headers
    assert int(exc.headers["Retry-After"]) >= 1
    assert exc.headers["X-RateLimit-Limit"] == "2"
    assert exc.headers["X-RateLimit-Remaining"] == "0"
    assert "X-RateLimit-Reset" in exc.headers


@pytest.mark.anyio
async def test_rate_limiter_dependency_disabled_config(monkeypatch):
    monkeypatch.setattr(config_service, "RATE_LIMIT_ENABLED", False)

    dep = RateLimiterDependency(tier="test", limit=1)
    request = MagicMock(spec=Request)
    request.state.user = MagicMock(id=103)
    response = Response()

    # Even with limit=1, multiple calls should not raise 429 when disabled
    for _ in range(5):
        await dep(request, response)


@pytest.mark.anyio
async def test_rate_limiter_dependency_pre_created_instances():
    assert rate_limit_ai.tier == "ai"
    assert rate_limit_heavy.tier == "heavy"
    assert rate_limit_default.tier == "default"

    factory_dep = rate_limit_dependency("ai", limit=10)
    assert factory_dep.tier == "ai"
    assert factory_dep.limit == 10
