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
"""Adversarial stress testing and empirical verification for Feature F10: Rate Limiting.

Empirically tests:
1. Rapid sequential requests exceeding tier limits (AI tier: 15 req/min, Heavy tier: 5 req/min, Default: 60 req/min)
   -> Asserts HTTP 429 with non-zero Retry-After and X-RateLimit headers.
2. Sliding window timestamp expiry and exact dynamic quota replenishment as old requests roll off.
3. Multi-threaded concurrency with high contention barrier synchronization -> Asserts absolute thread safety,
   zero race conditions, and exact quota admission under parallel thread hammer.
4. Asyncio concurrent requests via RateLimiterDependency -> Asserts clean coroutine handling and exact 429 status.
5. Key isolation across distinct users and tier buckets -> Asserts no cross-tenant quota contamination.
6. IP spoofing resistance -> Asserts that authenticated user ID always takes precedence over spoofed
   X-Forwarded-For, X-Real-IP, or client headers.
7. Amortized performance and memory leak prevention under high churn.
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import threading
import time
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.testclient import TestClient
import pytest

from src.auth.auth_guard import get_current_user
from src.common.rate_limiter import (
    RateLimiterDependency,
    SlidingWindowRateLimiter,
    rate_limit_ai,
    rate_limit_default,
    rate_limit_heavy,
    rate_limiter,
    resolve_rate_limit_identity,
)
from src.config.config_service import config_service
from src.users.user_model import UserModel, UserRoleEnum


@pytest.fixture(autouse=True)
def reset_rate_limiter_state():
    """Ensure global rate limiter is fresh before and after every test."""
    rate_limiter.reset()
    orig_enabled = config_service.RATE_LIMIT_ENABLED
    orig_ai = config_service.RATE_LIMIT_AI_PER_MINUTE
    orig_heavy = config_service.RATE_LIMIT_HEAVY_PER_MINUTE
    orig_default = config_service.RATE_LIMIT_DEFAULT_PER_MINUTE
    yield
    rate_limiter.reset()
    config_service.RATE_LIMIT_ENABLED = orig_enabled
    config_service.RATE_LIMIT_AI_PER_MINUTE = orig_ai
    config_service.RATE_LIMIT_HEAVY_PER_MINUTE = orig_heavy
    config_service.RATE_LIMIT_DEFAULT_PER_MINUTE = orig_default


# ==============================================================================
# 1. RAPID SEQUENTIAL REQUESTS EXCEEDING TIER LIMITS
# ==============================================================================
class TestRapidSequentialRequests:
    """Stress tests rapid sequential requests against configured tier limits."""

    @pytest.mark.anyio
    async def test_ai_tier_sequential_burst_throttles_at_15(self):
        """AI tier allows exactly 15 requests and throttles on the 16th with HTTP 429."""
        dep = rate_limit_ai
        user = UserModel(id=1001, email="ai_user@theiconic.com.au", roles=[UserRoleEnum.USER], name="AI User")
        req = MagicMock(spec=Request)
        req.state.user = user
        req.url.path = "/api/workflows-executor/generate_text"

        # 15 requests must succeed
        for i in range(15):
            res = Response()
            await dep(req, res)
            assert res.headers["X-RateLimit-Limit"] == "15"
            assert res.headers["X-RateLimit-Remaining"] == str(14 - i)
            assert "X-RateLimit-Reset" in res.headers

        # 16th request must raise HTTP 429
        res_blocked = Response()
        with pytest.raises(HTTPException) as exc_info:
            await dep(req, res_blocked)

        exc = exc_info.value
        assert exc.status_code == status.HTTP_429_TOO_MANY_REQUESTS
        assert "Retry-After" in exc.headers
        retry_after = int(exc.headers["Retry-After"])
        assert 1 <= retry_after <= 60
        assert exc.headers["X-RateLimit-Limit"] == "15"
        assert exc.headers["X-RateLimit-Remaining"] == "0"
        assert "X-RateLimit-Reset" in exc.headers
        assert "Rate limit exceeded" in exc.detail

        # 17th request must also be blocked
        with pytest.raises(HTTPException) as exc_info_2:
            await dep(req, res_blocked)
        assert exc_info_2.value.status_code == status.HTTP_429_TOO_MANY_REQUESTS

    @pytest.mark.anyio
    async def test_heavy_tier_sequential_burst_throttles_at_5(self):
        """Heavy tier allows exactly 5 requests and throttles on the 6th with HTTP 429."""
        dep = rate_limit_heavy
        user = UserModel(id=1002, email="heavy_user@theiconic.com.au", roles=[UserRoleEnum.USER], name="Heavy User")
        req = MagicMock(spec=Request)
        req.state.user = user
        req.url.path = "/api/workbench/render"

        # 5 requests must succeed
        for i in range(5):
            res = Response()
            await dep(req, res)
            assert res.headers["X-RateLimit-Limit"] == "5"
            assert res.headers["X-RateLimit-Remaining"] == str(4 - i)
            assert "X-RateLimit-Reset" in res.headers

        # 6th request must be rejected with 429
        res_blocked = Response()
        with pytest.raises(HTTPException) as exc_info:
            await dep(req, res_blocked)

        exc = exc_info.value
        assert exc.status_code == status.HTTP_429_TOO_MANY_REQUESTS
        assert "Retry-After" in exc.headers
        assert int(exc.headers["Retry-After"]) >= 1
        assert exc.headers["X-RateLimit-Limit"] == "5"
        assert exc.headers["X-RateLimit-Remaining"] == "0"

    @pytest.mark.anyio
    async def test_default_tier_sequential_burst_throttles_at_60(self):
        """Default tier allows exactly 60 requests and throttles on the 61st."""
        dep = rate_limit_default
        user = UserModel(id=1003, email="default_user@theiconic.com.au", roles=[UserRoleEnum.USER], name="Default User")
        req = MagicMock(spec=Request)
        req.state.user = user
        req.url.path = "/api/general/resource"

        for i in range(60):
            res = Response()
            await dep(req, res)
            assert res.headers["X-RateLimit-Limit"] == "60"
            assert res.headers["X-RateLimit-Remaining"] == str(59 - i)

        with pytest.raises(HTTPException) as exc_info:
            await dep(req, Response())
        assert exc_info.value.status_code == status.HTTP_429_TOO_MANY_REQUESTS
        assert exc_info.value.headers["X-RateLimit-Limit"] == "60"
        assert exc_info.value.headers["X-RateLimit-Remaining"] == "0"

    def test_fastapi_app_full_roundtrip_rate_limiting(self):
        """Exercises rate limiting through an actual FastAPI HTTP stack with TestClient."""
        app = FastAPI()

        @app.post("/api/heavy-action", dependencies=[Depends(rate_limit_heavy)])
        def heavy_action():
            return {"status": "ok"}

        mock_user = UserModel(id=2001, email="test_api@theiconic.com.au", roles=[UserRoleEnum.USER], name="Test API User")
        app.dependency_overrides[get_current_user] = lambda: mock_user
        client = TestClient(app)

        # 5 successful invocations
        for _ in range(5):
            resp = client.post("/api/heavy-action")
            assert resp.status_code == 200
            assert resp.json() == {"status": "ok"}
            assert resp.headers["X-RateLimit-Limit"] == "5"

        # 6th invocation must return 429
        resp = client.post("/api/heavy-action")
        assert resp.status_code == 429
        assert "Retry-After" in resp.headers
        assert int(resp.headers["Retry-After"]) >= 1
        assert resp.headers["X-RateLimit-Limit"] == "5"
        assert resp.headers["X-RateLimit-Remaining"] == "0"


# ==============================================================================
# 2. SLIDING WINDOW TIMESTAMP EXPIRY & QUOTA REFILL
# ==============================================================================
class TestSlidingWindowExpiryAndRefill:
    """Verifies that time advancement dynamically frees slots in the sliding window."""

    def test_precise_sliding_window_partial_refill(self, monkeypatch):
        """Verifies that as each individual request timestamp rolls past window_seconds,
        exactly one quota slot is dynamically restored."""
        limiter = SlidingWindowRateLimiter()
        key = "dynamic_refill_key"
        limit = 3
        window = 30.0

        current_time = 1000.0
        monkeypatch.setattr(time, "monotonic", lambda: current_time)

        # Request 1 at t = 1000.0
        allowed, remaining, retry_after, _ = limiter.is_allowed(key, limit=limit, window_seconds=window)
        assert allowed is True
        assert remaining == 2

        # Request 2 at t = 1005.0
        current_time = 1005.0
        allowed, remaining, _, _ = limiter.is_allowed(key, limit=limit, window_seconds=window)
        assert allowed is True
        assert remaining == 1

        # Request 3 at t = 1010.0 (quota exhausted)
        current_time = 1010.0
        allowed, remaining, _, _ = limiter.is_allowed(key, limit=limit, window_seconds=window)
        assert allowed is True
        assert remaining == 0

        # Request 4 at t = 1015.0 -> blocked!
        current_time = 1015.0
        allowed, remaining, retry_after, _ = limiter.is_allowed(key, limit=limit, window_seconds=window)
        assert allowed is False
        assert remaining == 0
        # Oldest request was at 1000.0. Window = 30.0. Expire at 1030.0.
        # At 1015.0, retry_after should be ceil(1030.0 - 1015.0) = 15
        assert retry_after == 15

        # Advance to t = 1030.1: Request 1 (at 1000.0) has fallen outside [1000.1, 1030.1]
        # But Request 2 (1005.0) and Request 3 (1010.0) remain inside.
        # Exactly ONE slot should now be available!
        current_time = 1030.1
        allowed, remaining, retry_after, _ = limiter.is_allowed(key, limit=limit, window_seconds=window)
        assert allowed is True
        assert remaining == 0  # Re-exhausted by this new request!

        # Immediate next request at 1030.2 -> blocked!
        current_time = 1030.2
        allowed, remaining, retry_after, _ = limiter.is_allowed(key, limit=limit, window_seconds=window)
        assert allowed is False
        # Oldest now is Request 2 at 1005.0. Expire at 1035.0.
        # At 1030.2, retry_after should be ceil(1035.0 - 1030.2) = 5
        assert retry_after == 5

        # Advance past all previous timestamps: t = 1080.0
        current_time = 1080.0
        # Should have full limit (3) fresh requests available
        for i in range(3):
            allowed, rem, _, _ = limiter.is_allowed(key, limit=limit, window_seconds=window)
            assert allowed is True
            assert rem == 2 - i

    def test_retry_after_mathematical_precision(self, monkeypatch):
        """Verifies Retry-After calculation precision across fractional offsets."""
        limiter = SlidingWindowRateLimiter()
        key = "precision_key"
        limit = 1
        window = 60.0

        current_time = 500.0
        monkeypatch.setattr(time, "monotonic", lambda: current_time)

        limiter.is_allowed(key, limit=limit, window_seconds=window)

        # Check retry_after at fractional offsets
        current_time = 500.1  # 59.9 left -> ceil is 60
        _, _, retry_after, _ = limiter.is_allowed(key, limit=limit, window_seconds=window)
        assert retry_after == 60

        current_time = 559.1  # 0.9 left -> ceil is 1
        _, _, retry_after, _ = limiter.is_allowed(key, limit=limit, window_seconds=window)
        assert retry_after == 1

        current_time = 559.99  # 0.01 left -> ceil is 1
        _, _, retry_after, _ = limiter.is_allowed(key, limit=limit, window_seconds=window)
        assert retry_after == 1

        current_time = 560.01  # expired -> allowed!
        allowed, _, _, _ = limiter.is_allowed(key, limit=limit, window_seconds=window)
        assert allowed is True


# ==============================================================================
# 3. CONCURRENT REQUESTS UNDER MULTI-THREADED / ASYNCIO LOAD
# ==============================================================================
class TestConcurrencyAndThreadSafety:
    """Stress tests multi-threaded contention and race condition resistance."""

    def test_multithreaded_high_contention_exact_quota_enforcement(self):
        """Fires 50 simultaneous threads hitting a limit of 10 at the exact same instant
        using a threading.Barrier. Proves zero race conditions and exact quota enforcement."""
        limiter = SlidingWindowRateLimiter()
        key = "contention_test_key"
        limit = 10
        thread_count = 50
        barrier = threading.Barrier(thread_count)

        results = []
        results_lock = threading.Lock()

        def worker():
            barrier.wait()  # Synchronize release of all 50 threads
            allowed, rem, retry, reset = limiter.is_allowed(key, limit=limit, window_seconds=60.0)
            with results_lock:
                results.append(allowed)

        threads = [threading.Thread(target=worker) for _ in range(thread_count)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        allowed_count = sum(1 for r in results if r is True)
        throttled_count = sum(1 for r in results if r is False)

        assert len(results) == thread_count
        assert allowed_count == limit, f"Expected exactly {limit} allowed requests, but got {allowed_count}"
        assert throttled_count == thread_count - limit, f"Expected {thread_count - limit} throttled, but got {throttled_count}"
        assert len(limiter._records[key]) == limit

    def test_multi_user_concurrent_matrix_no_crosstalk(self):
        """Fires 100 concurrent threads across 10 distinct users (10 requests per user)
        with limit=5 per user. Verifies each user gets exactly 5 allowed and 5 throttled."""
        limiter = SlidingWindowRateLimiter()
        limit_per_user = 5
        num_users = 10
        requests_per_user = 10

        user_allowed = {f"user_{u}": 0 for u in range(num_users)}
        user_throttled = {f"user_{u}": 0 for u in range(num_users)}
        lock = threading.Lock()

        def worker(user_id):
            key = f"ai:user_{user_id}"
            allowed, _, _, _ = limiter.is_allowed(key, limit=limit_per_user, window_seconds=60.0)
            with lock:
                if allowed:
                    user_allowed[f"user_{user_id}"] += 1
                else:
                    user_throttled[f"user_{user_id}"] += 1

        with ThreadPoolExecutor(max_workers=30) as pool:
            futures = []
            for u in range(num_users):
                for _ in range(requests_per_user):
                    futures.append(pool.submit(worker, u))
            for f in futures:
                f.result()

        for u in range(num_users):
            uname = f"user_{u}"
            assert user_allowed[uname] == limit_per_user, (
                f"{uname} expected {limit_per_user} allowed, got {user_allowed[uname]}"
            )
            assert user_throttled[uname] == requests_per_user - limit_per_user, (
                f"{uname} expected {requests_per_user - limit_per_user} throttled, got {user_throttled[uname]}"
            )

    @pytest.mark.anyio
    async def test_asyncio_concurrent_gather_race_conditions(self):
        """Exercises 40 concurrent coroutines via asyncio.gather on RateLimiterDependency."""
        dep = RateLimiterDependency(tier="concurrent_ai", limit=12)
        req = MagicMock(spec=Request)
        req.state.user = UserModel(id=5555, email="async@theiconic.com.au", roles=[UserRoleEnum.USER], name="Async User")
        req.url.path = "/api/workflows-executor/generate_image"

        async def make_call():
            res = Response()
            await dep(req, res)
            return "ok"

        tasks = [make_call() for _ in range(40)]
        outcomes = await asyncio.gather(*tasks, return_exceptions=True)

        successes = [o for o in outcomes if o == "ok"]
        throttles = [o for o in outcomes if isinstance(o, HTTPException) and o.status_code == 429]
        others = [o for o in outcomes if o != "ok" and not isinstance(o, HTTPException)]

        assert len(others) == 0, f"Unexpected exceptions: {others}"
        assert len(successes) == 12, f"Expected 12 successes, got {len(successes)}"
        assert len(throttles) == 28, f"Expected 28 throttles, got {len(throttles)}"


# ==============================================================================
# 4. KEY ISOLATION ACROSS USERS AND TIERS
# ==============================================================================
class TestKeyIsolation:
    """Verifies that quotas are strictly partitioned by user and tier."""

    def test_user_a_rate_limit_does_not_affect_user_b(self):
        """User A exhausting quota does not affect User B on the same tier."""
        limiter = SlidingWindowRateLimiter()
        limit = 3

        # User A makes 3 requests -> exhausts quota
        for _ in range(limit):
            assert limiter.is_allowed("ai:user_A", limit=limit)[0] is True
        assert limiter.is_allowed("ai:user_A", limit=limit)[0] is False

        # User B makes 3 requests -> must all succeed
        for _ in range(limit):
            assert limiter.is_allowed("ai:user_B", limit=limit)[0] is True
        assert limiter.is_allowed("ai:user_B", limit=limit)[0] is False

        # User C makes requests -> unaffected
        assert limiter.is_allowed("ai:user_C", limit=limit)[0] is True

    def test_same_user_different_tiers_are_isolated(self):
        """User A exhausting AI tier does not block Heavy or Default tier."""
        limiter = SlidingWindowRateLimiter()

        # User A exhausts AI tier (limit 15)
        for _ in range(15):
            assert limiter.is_allowed("ai:user_100", limit=15)[0] is True
        assert limiter.is_allowed("ai:user_100", limit=15)[0] is False

        # Heavy tier for User A is still 100% available (limit 5)
        for _ in range(5):
            assert limiter.is_allowed("heavy:user_100", limit=5)[0] is True
        assert limiter.is_allowed("heavy:user_100", limit=5)[0] is False

        # Default tier for User A is still 100% available (limit 60)
        assert limiter.is_allowed("default:user_100", limit=60)[0] is True

    def test_user_id_vs_email_key_formatting_no_collision(self):
        """Verifies proper distinction between ID and email identity representations."""
        limiter = SlidingWindowRateLimiter()
        # "user_123" vs "user_1234"
        limiter.is_allowed("ai:user_123", limit=1)
        assert limiter.is_allowed("ai:user_123", limit=1)[0] is False
        assert limiter.is_allowed("ai:user_1234", limit=1)[0] is True


# ==============================================================================
# 5. IP SPOOFING RESISTANCE
# ==============================================================================
class TestIPSpoofingResistance:
    """Verifies that authenticated user identity strictly takes precedence
    over spoofed X-Forwarded-For, X-Real-IP, or client IP headers."""

    @pytest.mark.anyio
    async def test_authenticated_user_spoofing_ip_headers_remains_throttled(self):
        """An authenticated attacker cannot bypass rate limiting by cycling X-Forwarded-For headers."""
        dep = rate_limit_heavy  # limit 5
        auth_user = UserModel(id=9999, email="attacker@theiconic.com.au", roles=[UserRoleEnum.USER], name="Attacker User")

        # Make 5 requests under different spoofed IPs
        spoofed_ips = [
            "1.1.1.1",
            "8.8.8.8",
            "192.168.1.100",
            "10.0.0.5",
            "172.16.0.1, 10.0.0.1",
        ]

        for ip in spoofed_ips:
            req = MagicMock(spec=Request)
            req.state.user = auth_user
            req.headers = {"X-Forwarded-For": ip, "X-Real-IP": ip}
            req.client.host = ip
            req.url.path = "/api/workbench/render"
            res = Response()
            # All 5 requests succeed, consuming the authenticated user's 5 slots
            await dep(req, res)

        # 6th request with yet another brand-new spoofed IP
        req_blocked = MagicMock(spec=Request)
        req_blocked.state.user = auth_user
        req_blocked.headers = {
            "X-Forwarded-For": "203.0.113.250",
            "X-Real-IP": "203.0.113.250",
        }
        req_blocked.client.host = "203.0.113.250"
        req_blocked.url.path = "/api/workbench/render"

        # MUST BE REJECTED despite fresh IP because identity is tied to user_9999
        with pytest.raises(HTTPException) as exc_info:
            await dep(req_blocked, Response())

        exc = exc_info.value
        assert exc.status_code == status.HTTP_429_TOO_MANY_REQUESTS
        assert exc.headers["X-RateLimit-Limit"] == "5"
        assert exc.headers["X-RateLimit-Remaining"] == "0"
        assert int(exc.headers["Retry-After"]) >= 1

    def test_resolve_identity_precedence_rules(self):
        """Tests identity resolution order:
        1. request.state.user.id
        2. request.state.user.email
        3. dependency_overrides[get_current_user]
        4. client IP (X-Forwarded-For -> X-Real-IP -> client.host -> 127.0.0.1)
        """
        # 1. User with id
        req1 = MagicMock(spec=Request)
        req1.state.user = MagicMock(id=42, email="user42@test.com")
        req1.headers = {"X-Forwarded-For": "1.2.3.4"}
        assert resolve_rate_limit_identity(req1) == "user_42"

        # 2. User with no id, but email
        req2 = MagicMock(spec=Request)
        req2.state.user = MagicMock(id=None, email="user42@test.com")
        req2.headers = {"X-Forwarded-For": "1.2.3.4"}
        assert resolve_rate_limit_identity(req2) == "user_user42@test.com"

        # 3. Unauthenticated request with X-Forwarded-For chain
        req3 = MagicMock(spec=Request)
        del req3.state.user
        req3.app.dependency_overrides = {}
        req3.headers = {"X-Forwarded-For": "  203.0.113.195  , 70.41.3.18, 150.172.238.178 "}
        assert resolve_rate_limit_identity(req3) == "ip_150.172.238.178"

        # 4. Unauthenticated request with empty X-Forwarded-For falling back to X-Real-IP
        req4 = MagicMock(spec=Request)
        del req4.state.user
        req4.app.dependency_overrides = {}
        req4.headers = {"X-Forwarded-For": "   ", "X-Real-IP": "198.51.100.22"}
        assert resolve_rate_limit_identity(req4) == "ip_198.51.100.22"

        # 5. Unauthenticated request falling back to client.host
        req5 = MagicMock(spec=Request)
        del req5.state.user
        req5.app.dependency_overrides = {}
        req5.headers = {}
        req5.client.host = "10.0.1.5"
        assert resolve_rate_limit_identity(req5) == "ip_10.0.1.5"

        # 6. Unauthenticated request with no headers and no client
        req6 = MagicMock(spec=Request)
        del req6.state.user
        req6.app.dependency_overrides = {}
        req6.headers = {}
        req6.client = None
        assert resolve_rate_limit_identity(req6) == "ip_127.0.0.1"


# ==============================================================================
# 6. EDGE CASES, MEMORY INTEGRITY & STABILITY
# ==============================================================================
class TestEdgeCasesAndMemoryIntegrity:
    """Stress tests boundary cases, zero limit, high-churn memory cleanup, and disabled mode."""

    def test_cleanup_expired_keys_purges_memory_under_churn(self, monkeypatch):
        """Simulates high churn with 200 ephemeral callers; ensures stale deques are pruned."""
        current_time = 100.0
        monkeypatch.setattr(time, "monotonic", lambda: current_time)

        limiter = SlidingWindowRateLimiter(cleanup_interval_seconds=10.0)

        # 200 ephemeral keys generated at t = 100.0
        for i in range(200):
            limiter.is_allowed(f"churn_user_{i}", limit=10, window_seconds=60.0)

        assert len(limiter._records) == 200

        # Fast forward time to t = 200.0 (past 60s window + 10s cleanup interval)
        current_time = 200.0

        # Next check should trigger _cleanup_expired and prune all 200 stale keys
        limiter.is_allowed("fresh_key", limit=10, window_seconds=60.0)

        # Stale keys must be evicted, leaving only "fresh_key"
        assert len(limiter._records) == 1
        assert "fresh_key" in limiter._records

    @pytest.mark.anyio
    async def test_disabled_rate_limiter_permits_unbounded_calls(self, monkeypatch):
        """When RATE_LIMIT_ENABLED=False, requests are never throttled."""
        monkeypatch.setattr(config_service, "RATE_LIMIT_ENABLED", False)

        dep = rate_limit_heavy  # Normally limit 5
        user = UserModel(id=77, email="dev@theiconic.com.au", roles=[UserRoleEnum.USER], name="Dev User")
        req = MagicMock(spec=Request)
        req.state.user = user

        # 50 requests must all succeed without 429
        for _ in range(50):
            res = Response()
            await dep(req, res)

    def test_rapid_burst_performance_1000_requests(self):
        """Validates that checking 1,000 rapid requests takes < 50ms (O(1) amortized deque)."""
        limiter = SlidingWindowRateLimiter()
        key = "perf_key"
        limit = 500

        start = time.perf_counter()
        for _ in range(1000):
            limiter.is_allowed(key, limit=limit, window_seconds=60.0)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        # 1,000 requests in Python memory should take < 50ms (typically ~2-5ms)
        assert elapsed_ms < 50.0, f"Performance too slow: {elapsed_ms:.2f}ms for 1000 checks"


# ==============================================================================
# 7. ROUTE-LEVEL ENDPOINT VERIFICATION ON LIVE FASTAPI APPLICATION
# ==============================================================================
class TestActualAppEndpointsRateLimiting:
    """Verifies that actual route dependencies in the application enforce rate limits."""

    def test_workflows_executor_generate_text_rate_limiting(self, workflows_client):
        """POST /api/workflows-executor/generate_text throttles on the 16th call under AI tier (15/min)."""
        from main import app as global_app
        from src.workflows_executor.workflows_executor_service import WorkflowsExecutorService

        mock_service = AsyncMock(spec=WorkflowsExecutorService)
        mock_service.generate_text = AsyncMock(return_value={"generated_text": "sample"})
        global_app.dependency_overrides[WorkflowsExecutorService] = lambda: mock_service

        payload = {
            "inputs": {"prompt": "Write creative copy"},
            "config": {"model": "gemini-2.0-flash", "temperature": 0.7},
        }

        # 15 requests allowed under AI tier
        for i in range(15):
            res = workflows_client.post("/api/workflows-executor/generate_text", json=payload)
            assert res.status_code == 200, f"Request {i+1} failed: {res.status_code} {res.text}"
            assert res.headers["X-RateLimit-Limit"] == "15"

        # 16th request must return 429
        res_blocked = workflows_client.post("/api/workflows-executor/generate_text", json=payload)
        assert res_blocked.status_code == 429
        assert "Retry-After" in res_blocked.headers
        assert int(res_blocked.headers["Retry-After"]) >= 1
        assert res_blocked.headers["X-RateLimit-Limit"] == "15"
        assert res_blocked.headers["X-RateLimit-Remaining"] == "0"

    def test_workflows_executor_generate_video_rate_limiting(self, workflows_client):
        """POST /api/workflows-executor/generate_video throttles on the 6th call under Heavy tier (5/min)."""
        from main import app as global_app
        from src.workflows_executor.workflows_executor_service import WorkflowsExecutorService

        mock_service = AsyncMock(spec=WorkflowsExecutorService)
        mock_service.generate_video = AsyncMock(return_value={"job_id": 999, "status": "completed"})
        global_app.dependency_overrides[WorkflowsExecutorService] = lambda: mock_service

        payload = {
            "workspace_id": 1,
            "inputs": {"prompt": "Runway video"},
            "config": {
                "model": "veo-2.0",
                "aspect_ratio": "16:9",
                "resolution": "1K",
                "brand_guidelines": False,
            },
        }

        # 5 requests allowed under Heavy tier
        for i in range(5):
            res = workflows_client.post("/api/workflows-executor/generate_video", json=payload)
            assert res.status_code == 200, f"Request {i+1} failed: {res.status_code} {res.text}"
            assert res.headers["X-RateLimit-Limit"] == "5"

        # 6th request must return 429
        res_blocked = workflows_client.post("/api/workflows-executor/generate_video", json=payload)
        assert res_blocked.status_code == 429
        assert "Retry-After" in res_blocked.headers
        assert int(res_blocked.headers["Retry-After"]) >= 1
        assert res_blocked.headers["X-RateLimit-Limit"] == "5"
        assert res_blocked.headers["X-RateLimit-Remaining"] == "0"

    def test_workbench_render_rate_limiting(self, api_client):
        """POST /api/workbench/render throttles on the 6th call under Heavy tier (5/min)."""
        from main import app as global_app
        from src.workbench.service import WorkbenchService

        mock_service = AsyncMock(spec=WorkbenchService)
        mock_service.render_timeline = AsyncMock(return_value=("/fake/rendered.mp4", "/fake/temp"))
        global_app.dependency_overrides[WorkbenchService] = lambda: mock_service

        payload = {
            "clips": [
                {
                    "assetId": "1",
                    "url": f"gs://{config_service.GENMEDIA_BUCKET}/video.mp4",
                    "startTime": 0.0,
                    "duration": 5.0,
                    "offset": 0.0,
                    "trackIndex": 0,
                    "type": "video",
                }
            ]
        }

        with patch("src.workbench.router.FileResponse"):
            # 5 requests allowed
            for i in range(5):
                res = api_client.post("/api/workbench/render", json=payload)
                assert res.status_code == 200, f"Request {i+1} failed: {res.status_code} {res.text}"
                assert res.headers["X-RateLimit-Limit"] == "5"

            # 6th request must return 429
            res_blocked = api_client.post("/api/workbench/render", json=payload)
            assert res_blocked.status_code == 429
            assert "Retry-After" in res_blocked.headers
            assert int(res_blocked.headers["Retry-After"]) >= 1
            assert res_blocked.headers["X-RateLimit-Limit"] == "5"
            assert res_blocked.headers["X-RateLimit-Remaining"] == "0"

