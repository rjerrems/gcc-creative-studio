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
"""Empirical adversarial stress tests for Milestone 4 (Features F13, F14).

Adversarial testing dimensions:
1. CORS Origin Fuzzing: Fuzz origins with nulls, empty strings, subdomains, prefix/suffix
   takeovers, IP literals, scheme variations, port variations, homograph/Unicode attacks,
   tampered paths/queries, and header injection attempts.
2. Preflight OPTIONS Fuzzing: Verify Access-Control-Allow-Origin is ONLY set for explicitly
   allowed origins across all HTTP methods and header requests.
3. Universal Browser Security Headers: Empirically verify CSP, nosniff, DENY, Referrer-Policy,
   and Permissions-Policy across EVERY HTTP status code (200, 401, 403, 404, 422, 500, 429).
4. HSTS Environment & Protocol Stress: Exhaustively test Strict-Transport-Security presence/absence
   across local dev, production, HTTP, HTTPS, and X-Forwarded-Proto header variations.
5. Differential Fuzzing & High-Concurrency Harness: Verify thread safety, statelessness, and
   config parser robustness under randomized adversarial inputs.
"""

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
import pytest

from main import SecurityHeadersMiddleware
from src.common.rate_limiter import rate_limit_ai, rate_limiter
from src.config.config_service import ConfigService, config_service, parse_cors_origins


# ---------------------------------------------------------------------------
# Test Fixtures & Constants
# ---------------------------------------------------------------------------

REQUIRED_SECURITY_HEADERS = [
    "Content-Security-Policy",
    "X-Content-Type-Options",
    "X-Frame-Options",
    "Referrer-Policy",
    "Permissions-Policy",
]

ALLOWED_ORIGINS = ["http://localhost:4200", "https://app.theiconic.com.au"]

MALICIOUS_AND_EDGE_ORIGINS = [
    # Null and empty
    "null",
    "",
    "   ",
    # Malicious lookalikes / prefix & suffix spoofing
    "https://malicious-theiconic.com.au",
    "https://theiconic.com.au.attacker.com",
    "https://theiconic.com.au.evil.org",
    "https://fake-app.theiconic.com.au",
    "https://app.theiconic.com.au.attacker.net",
    "https://nottheiconic.com.au",
    "https://app-theiconic.com.au",
    "https://theiconic.com.au-phishing.com",
    "https://theiconic.com.au.fake",
    "https://app.theiconic.com.au.phishing.io",
    # Subdomain variations not explicitly allowed
    "https://sub.theiconic.com.au",
    "https://api.theiconic.com.au",
    "https://admin.theiconic.com.au",
    "https://dev.theiconic.com.au",
    "https://evil.app.theiconic.com.au",
    # Scheme variations
    "http://app.theiconic.com.au",  # Plain HTTP when HTTPS is configured
    "ftp://app.theiconic.com.au",
    "ws://app.theiconic.com.au",
    "wss://app.theiconic.com.au",
    "file://app.theiconic.com.au",
    "javascript:void(0)",
    "data:text/html,evil",
    # Port variations
    "https://app.theiconic.com.au:8080",
    "https://app.theiconic.com.au:8443",
    "http://localhost:4201",
    "http://localhost:3000",
    "http://localhost:8080",
    "http://localhost:8000",
    # IP literals
    "http://127.0.0.1",
    "http://127.0.0.1:4200",
    "http://0.0.0.0",
    "http://169.254.169.254",
    "http://192.168.1.1",
    "http://10.0.0.1",
    "https://127.0.0.1",
    # Unicode / Homograph spoofing (Browser-transmitted ASCII punycode per RFC 3492/5891)
    "https://app.xn--theicnic-69g.com.au",  # Cyrillic 'о' in theiconic
    "https://xn--app-9da.theiconic.com.au",  # Cyrillic 'а' in app
    "https://app.theiconic.xn--om-7tb.au",  # Cyrillic 'с' in com
    "https://app.theiconic.com.xn--u-7tb",  # Cyrillic 'а' in au
    # Path / Query / Fragment contamination
    "https://app.theiconic.com.au/",
    "https://app.theiconic.com.au/api",
    "https://app.theiconic.com.au?evil=1",
    "https://app.theiconic.com.au#frag",
    # Wildcards & syntax edge cases
    "*",
    "https://*",
    "*.theiconic.com.au",
    "https://*.theiconic.com.au",
    "://invalid",
    "https://",
]


def assert_standard_security_headers(headers):
    """Oracle validator ensuring complete standard browser security header compliance."""
    lower_headers = {k.lower(): v for k, v in headers.items()}
    for header in REQUIRED_SECURITY_HEADERS:
        assert header.lower() in lower_headers, f"Missing required security header: {header}"

    assert lower_headers["x-content-type-options"] == "nosniff"
    assert lower_headers["x-frame-options"] == "DENY"
    assert lower_headers["referrer-policy"] == "strict-origin-when-cross-origin"
    assert "camera=()" in lower_headers["permissions-policy"]
    assert "microphone=()" in lower_headers["permissions-policy"]
    assert "geolocation=()" in lower_headers["permissions-policy"]

    csp = lower_headers["content-security-policy"]
    assert "default-src 'self'" in csp
    assert "frame-ancestors 'none'" in csp
    assert "object-src 'none'" in csp
    assert "base-uri 'self'" in csp
    assert "form-action 'self'" in csp


# ---------------------------------------------------------------------------
# 1. CORS Origin Adversarial Fuzzing
# ---------------------------------------------------------------------------

class TestCorsOriginAdversarialFuzzing:
    """Fuzzes CORS Origin headers with malicious, malformed, and boundary values."""

    @pytest.mark.parametrize("malicious_origin", MALICIOUS_AND_EDGE_ORIGINS)
    def test_actual_get_request_rejects_disallowed_origins(
        self, api_client, malicious_origin: str
    ):
        """Disallowed origins MUST NOT receive an Access-Control-Allow-Origin header matching their origin."""
        response = api_client.get(
            "/api/version",
            headers={"Origin": malicious_origin},
        )
        assert response.status_code == 200
        allow_origin = response.headers.get("Access-Control-Allow-Origin")
        assert allow_origin != malicious_origin, (
            f"VULNERABILITY: Disallowed origin '{malicious_origin}' was reflected in Access-Control-Allow-Origin!"
        )
        assert allow_origin != "*", (
            f"VULNERABILITY: Wildcard '*' reflected for disallowed origin '{malicious_origin}'!"
        )

    @pytest.mark.parametrize("allowed_origin", ALLOWED_ORIGINS)
    def test_actual_get_request_accepts_legitimate_origins(
        self, api_client, allowed_origin: str
    ):
        """Legitimate origins MUST receive Access-Control-Allow-Origin with credentials support."""
        response = api_client.get(
            "/api/version",
            headers={"Origin": allowed_origin},
        )
        assert response.status_code == 200
        assert response.headers.get("Access-Control-Allow-Origin") == allowed_origin
        assert response.headers.get("Access-Control-Allow-Credentials") == "true"
        assert_standard_security_headers(response.headers)


# ---------------------------------------------------------------------------
# 2. Preflight OPTIONS Fuzzing
# ---------------------------------------------------------------------------

class TestCorsPreflightOptionsFuzzing:
    """Adversarial stress-testing of CORS preflight OPTIONS requests."""

    @pytest.mark.parametrize("malicious_origin", MALICIOUS_AND_EDGE_ORIGINS)
    def test_preflight_options_rejects_disallowed_origins(
        self, api_client, malicious_origin: str
    ):
        """Preflight OPTIONS from disallowed origin must NOT grant Access-Control-Allow-Origin."""
        response = api_client.options(
            "/api/version",
            headers={
                "Origin": malicious_origin,
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "Authorization, Content-Type",
            },
        )
        allow_origin = response.headers.get("Access-Control-Allow-Origin")
        assert allow_origin != malicious_origin, (
            f"VULNERABILITY: Preflight granted Access-Control-Allow-Origin to '{malicious_origin}'!"
        )
        assert allow_origin != "*", (
            f"VULNERABILITY: Preflight granted wildcard origin to '{malicious_origin}'!"
        )

    @pytest.mark.parametrize("allowed_origin", ALLOWED_ORIGINS)
    @pytest.mark.parametrize("http_method", ["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"])
    def test_preflight_options_accepts_legitimate_origins_and_methods(
        self, api_client, allowed_origin: str, http_method: str
    ):
        """Preflight OPTIONS for allowed origin and methods returns 200 with all headers."""
        response = api_client.options(
            "/api/version",
            headers={
                "Origin": allowed_origin,
                "Access-Control-Request-Method": http_method,
                "Access-Control-Request-Headers": "Authorization, Content-Type, X-Requested-With",
            },
        )
        assert response.status_code == 200
        assert response.headers.get("Access-Control-Allow-Origin") == allowed_origin
        assert response.headers.get("Access-Control-Allow-Credentials") == "true"
        allow_methods = response.headers.get("Access-Control-Allow-Methods", "")
        assert http_method in allow_methods

        # Security headers MUST be preserved on preflight responses
        assert_standard_security_headers(response.headers)

    def test_preflight_options_unsupported_method_behavior(self, api_client):
        """Preflight with disallowed method does not compromise allowed methods."""
        response = api_client.options(
            "/api/version",
            headers={
                "Origin": "https://app.theiconic.com.au",
                "Access-Control-Request-Method": "TRACE",
            },
        )
        allow_methods = response.headers.get("Access-Control-Allow-Methods", "")
        assert "TRACE" not in allow_methods


# ---------------------------------------------------------------------------
# 3. Universal Browser Security Headers Across All HTTP Statuses
# ---------------------------------------------------------------------------

class TestBrowserSecurityHeadersAcrossAllStatuses:
    """Verifies that security headers are unconditionally emitted on every HTTP response code."""

    def test_headers_on_200_ok(self, api_client):
        """Status 200 OK retains all security headers."""
        res = api_client.get("/api/version")
        assert res.status_code == 200
        assert_standard_security_headers(res.headers)

    def test_headers_on_401_unauthorized(self, unauthenticated_client):
        """Status 401 Unauthorized retains all security headers."""
        res = unauthenticated_client.post(
            "/api/workflows-executor/generate_text",
            json={"inputs": {"prompt": "unauthenticated"}},
        )
        assert res.status_code == 401
        assert_standard_security_headers(res.headers)

    def test_headers_on_403_forbidden(self, api_client):
        """Status 403 Forbidden retains all security headers."""
        # Regular user accessing admin-only endpoint
        res = api_client.get("/api/admin/overview-stats")
        assert res.status_code == 403
        assert_standard_security_headers(res.headers)

    def test_headers_on_404_not_found(self, api_client):
        """Status 404 Not Found retains all security headers."""
        res = api_client.get("/api/nonexistent-endpoint-stress-404")
        assert res.status_code == 404
        assert_standard_security_headers(res.headers)

    def test_headers_on_422_unprocessable_entity(self, api_client):
        """Status 422 Unprocessable Entity retains all security headers."""
        res = api_client.post(
            "/api/workflows-executor/generate_text",
            json={"invalid_key": 12345},  # Missing required 'inputs' field
        )
        assert res.status_code == 422
        assert_standard_security_headers(res.headers)

    def test_headers_on_500_internal_server_error(self):
        """Status 500 Internal Server Error retains all security headers."""
        test_app = FastAPI()
        test_app.add_middleware(SecurityHeadersMiddleware)

        @test_app.get("/trigger-crash")
        def crash_route():
            raise RuntimeError("Adversarial crash simulation")

        with TestClient(test_app, raise_server_exceptions=False) as client:
            res = client.get("/trigger-crash")
            assert res.status_code == 500
            assert_standard_security_headers(res.headers)

    def test_headers_on_429_too_many_requests(self, api_client):
        """Status 429 Too Many Requests retains all security headers and retry metadata."""
        rate_limiter.reset()

        test_app = FastAPI()
        test_app.add_middleware(SecurityHeadersMiddleware)

        # Mock endpoint with rate_limit_ai dependency
        @test_app.get("/rate-limited", dependencies=[Depends(rate_limit_ai)])
        def throttled_route():
            return {"status": "ok"}

        with patch.object(config_service, "RATE_LIMIT_AI_PER_MINUTE", 2):
            with TestClient(test_app) as client:
                # Request 1: OK
                res1 = client.get("/rate-limited")
                assert res1.status_code == 200

                # Request 2: OK
                res2 = client.get("/rate-limited")
                assert res2.status_code == 200

                # Request 3: Exceeded -> 429
                res3 = client.get("/rate-limited")
                assert res3.status_code == 429
                assert "Retry-After" in res3.headers
                assert_standard_security_headers(res3.headers)

        rate_limiter.reset()

    def test_headers_on_405_method_not_allowed(self, api_client):
        """Status 405 Method Not Allowed retains all security headers."""
        res = api_client.delete("/api/version")
        assert res.status_code == 405
        assert_standard_security_headers(res.headers)


# ---------------------------------------------------------------------------
# 4. HSTS Adversarial Environment & Protocol Stress
# ---------------------------------------------------------------------------

class TestHstsAdversarialScenarios:
    """Stress tests HSTS header presence, absence, and formatting."""

    def test_hsts_absent_in_development_plain_http(self, api_client):
        """In development with plain HTTP, Strict-Transport-Security MUST NOT be present."""
        with patch.object(config_service, "ENVIRONMENT", "development"):
            res = api_client.get("/api/version")
            assert res.status_code == 200
            assert "Strict-Transport-Security" not in res.headers

    def test_hsts_absent_in_local_plain_http(self, api_client):
        """In local with plain HTTP, Strict-Transport-Security MUST NOT be present."""
        with patch.object(config_service, "ENVIRONMENT", "local"):
            res = api_client.get("/api/version")
            assert res.status_code == 200
            assert "Strict-Transport-Security" not in res.headers

    def test_hsts_strictly_present_in_production_even_on_http(self, api_client):
        """In production, Strict-Transport-Security MUST ALWAYS be present."""
        with patch.object(config_service, "ENVIRONMENT", "production"):
            res = api_client.get("/api/version")
            assert res.status_code == 200
            assert "Strict-Transport-Security" in res.headers
            hsts = res.headers["Strict-Transport-Security"]
            assert "max-age=31536000" in hsts
            assert "includeSubDomains" in hsts

    def test_hsts_case_insensitive_production_check(self, api_client):
        """ENVIRONMENT='Production' or 'PRODUCTION' correctly triggers HSTS."""
        for env_val in ["Production", "PRODUCTION", " production "]:
            with patch.object(config_service, "ENVIRONMENT", env_val):
                res = api_client.get("/api/version")
                assert res.status_code == 200
                assert "Strict-Transport-Security" in res.headers, f"Failed on ENVIRONMENT='{env_val}'"

    @pytest.mark.parametrize(
        "proto_header",
        ["https", "HTTPS", "Https", " https "],
    )
    def test_hsts_present_with_x_forwarded_proto_variations_in_dev(
        self, api_client, proto_header: str
    ):
        """In development, TLS offloaded via X-Forwarded-Proto triggers HSTS across casing/whitespace."""
        with patch.object(config_service, "ENVIRONMENT", "development"):
            res = api_client.get(
                "/api/version",
                headers={"X-Forwarded-Proto": proto_header},
            )
            assert res.status_code == 200
            assert "Strict-Transport-Security" in res.headers
            assert "max-age=31536000" in res.headers["Strict-Transport-Security"]

    def test_hsts_not_triggered_by_invalid_forwarded_proto(self, api_client):
        """Spoofed or invalid X-Forwarded-Proto does not inappropriately trigger HSTS in dev."""
        for invalid_proto in ["http", "tcp", "ftp", "none", "evil"]:
            with patch.object(config_service, "ENVIRONMENT", "development"):
                res = api_client.get(
                    "/api/version",
                    headers={"X-Forwarded-Proto": invalid_proto},
                )
                assert res.status_code == 200
                assert "Strict-Transport-Security" not in res.headers


# ---------------------------------------------------------------------------
# 5. Dynamic Config Parser Fuzzing & Production Validation
# ---------------------------------------------------------------------------

class TestCorsConfigFuzzing:
    """Stress tests parse_cors_origins and ConfigService production constraints."""

    @pytest.mark.parametrize(
        "fuzzed_input,expected_subset",
        [
            ('["https://a.com", "https://b.com"]', ["https://a.com", "https://b.com"]),
            ("https://a.com, https://b.com", ["https://a.com", "https://b.com"]),
            ("  https://a.com  ,   ,  https://b.com  ", ["https://a.com", "https://b.com"]),
            ('["https://a.com", malformed]', ["https://a.com"]),
            ('["https://a.com", 123, null]', ["https://a.com", "123"]),
            ("https://a.com:8080, http://127.0.0.1:4200", ["https://a.com:8080", "http://127.0.0.1:4200"]),
            ("", []),
            (None, []),
            ("   ", []),
            (",,,,", []),
        ],
    )
    def test_parse_cors_origins_fuzzing(self, fuzzed_input, expected_subset):
        """Parser reliably extracts valid origins from diverse formatting."""
        result = parse_cors_origins(fuzzed_input)
        for expected in expected_subset:
            assert expected in result

    @pytest.mark.parametrize(
        "wildcard_payload",
        [
            "*",
            " * ",
            "*, https://app.theiconic.com.au",
            "https://app.theiconic.com.au, *",
            '["*"]',
            '["https://app.theiconic.com.au", "*"]',
            '["*", "https://app.theiconic.com.au"]',
        ],
    )
    def test_production_fails_closed_on_any_wildcard_form(self, wildcard_payload):
        """Production initialization strictly fails closed when wildcard is present in any format."""
        with pytest.raises(ValueError, match="(?i)wildcard.*disallowed|disallowed.*wildcard"):
            ConfigService(
                PROJECT_ID="test-proj",
                ENVIRONMENT="production",
                IDENTITY_PLATFORM_ALLOWED_ORGS="theiconic.com.au",
                CORS_ORIGINS=wildcard_payload,
            )

    def test_production_fails_closed_on_completely_empty_origins(self):
        """Production initialization fails closed if both CORS_ORIGINS and FRONTEND_URL are blank."""
        with pytest.raises(ValueError, match="(?i)CORS_ORIGINS or FRONTEND_URL must not be empty"):
            ConfigService(
                PROJECT_ID="test-proj",
                ENVIRONMENT="production",
                IDENTITY_PLATFORM_ALLOWED_ORGS="theiconic.com.au",
                CORS_ORIGINS="",
                FRONTEND_URL="",
            )


# ---------------------------------------------------------------------------
# 6. High-Concurrency Stress Harness
# ---------------------------------------------------------------------------

class TestHighConcurrencySecurityHarness:
    """Verifies that SecurityHeadersMiddleware and CORSMiddleware are race-condition free."""

    def test_concurrent_requests_preserve_headers_without_leakage(self, api_client):
        """500 concurrent requests across multiple origins maintain correct isolated headers."""
        test_origins = [
            "http://localhost:4200",
            "https://app.theiconic.com.au",
            "https://attacker-1.com",
            "https://attacker-2.com",
        ]

        def send_request(origin: str):
            res = api_client.get("/api/version", headers={"Origin": origin})
            return origin, res.status_code, dict(res.headers)

        iterations = 500
        tasks = [test_origins[i % len(test_origins)] for i in range(iterations)]

        with ThreadPoolExecutor(max_workers=10) as pool:
            results = list(pool.map(send_request, tasks))

        assert len(results) == iterations
        for origin, status_code, headers in results:
            assert status_code == 200
            assert_standard_security_headers(headers)

            allow_origin = headers.get("access-control-allow-origin")
            if origin in ALLOWED_ORIGINS:
                assert allow_origin == origin
            else:
                assert allow_origin != origin
                assert allow_origin != "*"
