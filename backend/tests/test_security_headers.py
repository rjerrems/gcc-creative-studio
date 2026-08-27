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
"""Integration tests for FastAPI browser security headers middleware (Feature F14)."""

from unittest.mock import patch

from src.config.config_service import config_service


class TestSecurityHeadersMiddleware:
    """Verifies that all responses carry the complete suite of security headers."""

    REQUIRED_HEADERS = [
        "X-Content-Type-Options",
        "X-Frame-Options",
        "Referrer-Policy",
        "Permissions-Policy",
        "Content-Security-Policy",
    ]

    def test_security_headers_present_on_root_endpoint(self, api_client):
        """GET / returns 200 OK with all standard security headers."""
        response = api_client.get("/")
        assert response.status_code == 200
        for header in self.REQUIRED_HEADERS:
            assert header in response.headers, f"Missing header {header} on GET /"

        assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert response.headers["X-Frame-Options"] == "DENY"
        assert response.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
        assert "camera=()" in response.headers["Permissions-Policy"]
        assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]

    def test_security_headers_present_on_api_version(self, api_client):
        """GET /api/version returns 200 OK with all standard security headers."""
        response = api_client.get("/api/version")
        assert response.status_code == 200
        assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert response.headers["X-Frame-Options"] == "DENY"
        assert response.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
        assert "microphone=()" in response.headers["Permissions-Policy"]
        assert "default-src 'self'" in response.headers["Content-Security-Policy"]

    def test_security_headers_present_on_404_not_found(self, api_client):
        """404 Not Found responses retain all browser security headers."""
        response = api_client.get("/api/nonexistent-route-for-testing-headers-404")
        assert response.status_code == 404
        for header in self.REQUIRED_HEADERS:
            assert header in response.headers, f"Missing header {header} on 404 response"
        assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert response.headers["X-Frame-Options"] == "DENY"

    def test_security_headers_present_on_401_unauthorized(self, unauthenticated_client):
        """401/403 Unauthorized responses retain all browser security headers."""
        response = unauthenticated_client.post(
            "/api/workflows-executor/generate_text",
            json={"inputs": {"prompt": "unauth"}},
        )
        assert response.status_code in [401, 403]
        for header in self.REQUIRED_HEADERS:
            assert header in response.headers, f"Missing header {header} on 401 response"

    def test_security_headers_present_on_422_validation_error(self, api_client):
        """422 Validation Error responses retain all browser security headers."""
        response = api_client.post(
            "/api/workspaces",
            json={"invalid_field_payload": 123},
        )
        assert response.status_code in [400, 422]
        for header in self.REQUIRED_HEADERS:
            assert header in response.headers, f"Missing header {header} on 422 response"

    def test_security_headers_present_on_500_internal_error(self):
        """500 Internal Server Error retains security headers."""
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from main import SecurityHeadersMiddleware

        test_app = FastAPI()
        test_app.add_middleware(SecurityHeadersMiddleware)

        @test_app.get("/error")
        def trigger_error():
            raise RuntimeError("Forced 500 error")

        with TestClient(test_app, raise_server_exceptions=False) as client:
            response = client.get("/error")
            assert response.status_code == 500
            assert response.headers.get("X-Content-Type-Options") == "nosniff"
            assert response.headers.get("X-Frame-Options") == "DENY"
            assert "Content-Security-Policy" in response.headers

    def test_hsts_header_enforced_in_production(self, api_client):
        """Strict-Transport-Security is present with max-age >= 31536000 in production."""
        with patch.object(config_service, "ENVIRONMENT", "production"):
            response = api_client.get("/api/version")
            assert response.status_code == 200
            assert "Strict-Transport-Security" in response.headers
            hsts = response.headers["Strict-Transport-Security"]
            assert "max-age=31536000" in hsts
            assert "includeSubDomains" in hsts

    def test_hsts_header_omitted_in_local_development(self, api_client):
        """Strict-Transport-Security is omitted in local/dev to avoid breaking localhost HTTP."""
        with patch.object(config_service, "ENVIRONMENT", "local"):
            response = api_client.get("/api/version")
            assert response.status_code == 200
            assert "Strict-Transport-Security" not in response.headers

    def test_hsts_on_https_request_in_development(self, api_client):
        """Strict-Transport-Security is present when x-forwarded-proto is https."""
        with patch.object(config_service, "ENVIRONMENT", "development"):
            response = api_client.get(
                "/api/version", headers={"x-forwarded-proto": "https"}
            )
            assert response.status_code == 200
            assert "Strict-Transport-Security" in response.headers
            hsts = response.headers["Strict-Transport-Security"]
            assert "max-age=31536000" in hsts

    def test_client_cannot_override_security_headers(self, api_client):
        """Client-supplied request headers attempting to tamper with security policies are ignored."""
        response = api_client.get(
            "/api/version",
            headers={
                "X-Content-Type-Options": "sniff",
                "X-Frame-Options": "ALLOW-FROM evil.com",
                "Referrer-Policy": "unsafe-url",
            },
        )
        assert response.status_code == 200
        assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert response.headers["X-Frame-Options"] == "DENY"
        assert response.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"

    def test_security_headers_present_on_cors_preflight_options(self, api_client):
        """CORS OPTIONS preflight response also includes security headers."""
        response = api_client.options(
            "/api/version",
            headers={
                "Origin": "http://localhost:4200",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert response.status_code == 200
        assert response.headers.get("X-Content-Type-Options") == "nosniff"
        assert response.headers.get("X-Frame-Options") == "DENY"
        assert "Content-Security-Policy" in response.headers
