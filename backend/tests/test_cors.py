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
"""Integration tests for FastAPI CORS middleware and preflight handling (Feature F13)."""

from unittest.mock import patch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from main import configure_cors


class TestCorsRuntimeBehavior:
    """Verifies CORS preflight and actual request negotiation with the main application."""

    def test_cors_preflight_options_for_allowed_origin(self, api_client):
        """OPTIONS preflight from allowed origin returns 200 with required CORS headers."""
        response = api_client.options(
            "/api/version",
            headers={
                "Origin": "http://localhost:4200",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "Authorization, Content-Type",
            },
        )
        assert response.status_code == 200
        assert response.headers.get("Access-Control-Allow-Origin") == "http://localhost:4200"
        assert response.headers.get("Access-Control-Allow-Credentials") == "true"
        allow_methods = response.headers.get("Access-Control-Allow-Methods", "")
        assert "GET" in allow_methods
        assert "OPTIONS" in allow_methods

    def test_cors_actual_get_request_includes_allow_origin(self, api_client):
        """GET request from allowed origin returns Access-Control-Allow-Origin header."""
        response = api_client.get(
            "/api/version",
            headers={"Origin": "http://localhost:4200"},
        )
        assert response.status_code == 200
        assert response.headers.get("Access-Control-Allow-Origin") == "http://localhost:4200"
        assert response.headers.get("Access-Control-Allow-Credentials") == "true"

    def test_cors_preflight_options_unauthorized_origin_rejected(self, api_client):
        """OPTIONS preflight from unauthorized origin does NOT receive Access-Control-Allow-Origin."""
        response = api_client.options(
            "/api/version",
            headers={
                "Origin": "https://malicious-attacker-site.com",
                "Access-Control-Request-Method": "GET",
            },
        )
        # Unauthorized origin must NOT be granted Access-Control-Allow-Origin
        assert response.headers.get("Access-Control-Allow-Origin") != "https://malicious-attacker-site.com"

    def test_cors_actual_request_unauthorized_origin_rejected(self, api_client):
        """GET request from unauthorized origin does not receive Access-Control-Allow-Origin."""
        response = api_client.get(
            "/api/version",
            headers={"Origin": "https://malicious-attacker-site.com"},
        )
        assert response.status_code == 200
        assert response.headers.get("Access-Control-Allow-Origin") != "https://malicious-attacker-site.com"

    def test_cors_post_preflight_options_workflow_endpoint(self, api_client):
        """OPTIONS preflight for heavy POST endpoint allows POST method and headers."""
        response = api_client.options(
            "/api/workflows-executor/generate_text",
            headers={
                "Origin": "http://localhost:4200",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Authorization, Content-Type",
            },
        )
        assert response.status_code == 200
        assert response.headers.get("Access-Control-Allow-Origin") == "http://localhost:4200"
        allow_methods = response.headers.get("Access-Control-Allow-Methods", "")
        assert "POST" in allow_methods


class TestCorsIsolatedConfigurations:
    """Verifies dynamic CORS setups (multi-origin, production isolation)."""

    def test_cors_production_multi_origin_handling(self):
        """In simulated production with multi-origin config, both origins are respected."""
        test_app = FastAPI()

        @test_app.get("/ping")
        def ping():
            return {"ping": "pong"}

        from src.config.config_service import ConfigService

        mock_config = ConfigService(
            PROJECT_ID="test-proj",
            ENVIRONMENT="production",
            IDENTITY_PLATFORM_ALLOWED_ORGS="theiconic.com.au",
            CORS_ORIGINS="https://app.theiconic.com.au, https://staging.theiconic.com.au",
        )

        with patch("main.config_service", mock_config):
            configure_cors(test_app)

        with TestClient(test_app) as client:
            # First origin
            res1 = client.get("/ping", headers={"Origin": "https://app.theiconic.com.au"})
            assert res1.headers.get("Access-Control-Allow-Origin") == "https://app.theiconic.com.au"
            assert res1.headers.get("Access-Control-Allow-Credentials") == "true"

            # Second origin
            res2 = client.get("/ping", headers={"Origin": "https://staging.theiconic.com.au"})
            assert res2.headers.get("Access-Control-Allow-Origin") == "https://staging.theiconic.com.au"

            # Third unauthorized origin
            res3 = client.get("/ping", headers={"Origin": "https://evil.com"})
            assert res3.headers.get("Access-Control-Allow-Origin") is None

    def test_cors_production_does_not_return_wildcard_with_credentials(self):
        """Production CORS never reflects '*' when credentials are true."""
        test_app = FastAPI()

        @test_app.get("/ping")
        def ping():
            return {"ping": "pong"}

        from src.config.config_service import ConfigService

        mock_config = ConfigService(
            PROJECT_ID="test-proj",
            ENVIRONMENT="production",
            IDENTITY_PLATFORM_ALLOWED_ORGS="theiconic.com.au",
            CORS_ORIGINS="https://app.theiconic.com.au",
        )

        with patch("main.config_service", mock_config):
            configure_cors(test_app)

        with TestClient(test_app) as client:
            res = client.get("/ping", headers={"Origin": "https://app.theiconic.com.au"})
            assert res.headers.get("Access-Control-Allow-Origin") != "*"
            assert res.headers.get("Access-Control-Allow-Origin") == "https://app.theiconic.com.au"
