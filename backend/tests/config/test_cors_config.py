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
"""Unit tests for CORS configuration and origin parsing in ConfigService (Feature F13)."""

import pytest

from src.config.config_service import ConfigService, parse_cors_origins


class TestCorsOriginParsingHelper:
    """Feature F13 unit tests for parse_cors_origins helper function."""

    def test_json_array_origins(self):
        raw = '["https://app.theiconic.com.au", "https://staging.theiconic.com.au"]'
        origins = parse_cors_origins(raw)
        assert origins == [
            "https://app.theiconic.com.au",
            "https://staging.theiconic.com.au",
        ]

    def test_comma_delimited_origins(self):
        raw = "https://app.theiconic.com.au, https://staging.theiconic.com.au "
        origins = parse_cors_origins(raw)
        assert origins == [
            "https://app.theiconic.com.au",
            "https://staging.theiconic.com.au",
        ]

    def test_empty_string_falls_back_to_frontend_url(self):
        origins = parse_cors_origins("", frontend_url="https://frontend.web.app")
        assert origins == ["https://frontend.web.app"]

    def test_malformed_json_falls_back_gracefully(self):
        raw = '["https://good.com", invalid_json]'
        origins = parse_cors_origins(raw)
        assert "https://good.com" in origins


class TestCorsConfigParsing:
    """Tests origin parsing, format normalization, and fallback mechanisms in ConfigService."""

    def test_cors_origins_empty_string_falls_back_to_frontend_url(self):
        """When CORS_ORIGINS is empty, falls back to [FRONTEND_URL]."""
        cfg = ConfigService(
            PROJECT_ID="test-proj",
            CORS_ORIGINS="",
            FRONTEND_URL="https://app.theiconic.com.au",
        )
        assert cfg.CORS_ORIGINS_LIST == ["https://app.theiconic.com.au"]

    def test_cors_origins_none_falls_back_to_frontend_url(self):
        """When CORS_ORIGINS is None, falls back to [FRONTEND_URL]."""
        cfg = ConfigService(
            PROJECT_ID="test-proj",
            CORS_ORIGINS=None,
            FRONTEND_URL="https://app.theiconic.com.au",
        )
        assert cfg.CORS_ORIGINS_LIST == ["https://app.theiconic.com.au"]

    def test_cors_origins_comma_delimited_single(self):
        """Single origin without commas is parsed correctly."""
        cfg = ConfigService(
            PROJECT_ID="test-proj",
            CORS_ORIGINS="https://app.theiconic.com.au",
        )
        assert cfg.CORS_ORIGINS_LIST == ["https://app.theiconic.com.au"]

    def test_cors_origins_comma_delimited_multiple(self):
        """Multiple comma-delimited origins are split into individual strings."""
        cfg = ConfigService(
            PROJECT_ID="test-proj",
            CORS_ORIGINS="https://app.theiconic.com.au, https://staging.theiconic.com.au, https://admin.theiconic.com.au",
        )
        assert cfg.CORS_ORIGINS_LIST == [
            "https://app.theiconic.com.au",
            "https://staging.theiconic.com.au",
            "https://admin.theiconic.com.au",
        ]

    def test_cors_origins_comma_delimited_with_extra_spaces_and_trailing_commas(self):
        """Whitespace is stripped and empty entries from trailing/multiple commas are dropped."""
        cfg = ConfigService(
            PROJECT_ID="test-proj",
            CORS_ORIGINS="  https://a.com  ,   ,  https://b.com  ,  ",
        )
        assert cfg.CORS_ORIGINS_LIST == ["https://a.com", "https://b.com"]

    def test_cors_origins_json_array(self):
        """Standard JSON array format (as supplied by Terraform) is parsed correctly."""
        cfg = ConfigService(
            PROJECT_ID="test-proj",
            CORS_ORIGINS='["https://app.theiconic.com.au", "https://staging.theiconic.com.au"]',
        )
        assert cfg.CORS_ORIGINS_LIST == [
            "https://app.theiconic.com.au",
            "https://staging.theiconic.com.au",
        ]

    def test_cors_origins_json_array_with_surrounding_whitespace(self):
        """JSON array with leading/trailing spaces is stripped before JSON decoding."""
        cfg = ConfigService(
            PROJECT_ID="test-proj",
            CORS_ORIGINS='   ["https://app.theiconic.com.au"]   ',
        )
        assert cfg.CORS_ORIGINS_LIST == ["https://app.theiconic.com.au"]

    def test_cors_origins_malformed_json_falls_back_gracefully(self):
        """Malformed JSON string falls back to comma split without crashing."""
        cfg = ConfigService(
            PROJECT_ID="test-proj",
            CORS_ORIGINS='["https://app.theiconic.com.au", invalid_json',
        )
        assert isinstance(cfg.CORS_ORIGINS_LIST, list)
        assert len(cfg.CORS_ORIGINS_LIST) >= 1
        assert "https://app.theiconic.com.au" in cfg.CORS_ORIGINS_LIST

    def test_cors_origins_preserves_port_numbers(self):
        """Local origins with non-standard ports are preserved exactly."""
        cfg = ConfigService(
            PROJECT_ID="test-proj",
            CORS_ORIGINS="http://localhost:3000, http://localhost:4200, http://127.0.0.1:8080",
        )
        assert cfg.CORS_ORIGINS_LIST == [
            "http://localhost:3000",
            "http://localhost:4200",
            "http://127.0.0.1:8080",
        ]


class TestCorsConfigProductionValidation:
    """Tests production security constraints and fail-closed validators."""

    def test_production_rejects_wildcard_literal(self):
        """In production, CORS_ORIGINS='*' must raise ValueError."""
        with pytest.raises(
            ValueError, match="(?i)wildcard.*disallowed|disallowed.*wildcard"
        ):
            ConfigService(
                PROJECT_ID="test-proj",
                ENVIRONMENT="production",
                IDENTITY_PLATFORM_ALLOWED_ORGS="theiconic.com.au",
                CORS_ORIGINS="*",
            )

    def test_production_rejects_wildcard_in_comma_list(self):
        """In production, wildcard '*' embedded in comma list must raise ValueError."""
        with pytest.raises(
            ValueError, match="(?i)wildcard.*disallowed|disallowed.*wildcard"
        ):
            ConfigService(
                PROJECT_ID="test-proj",
                ENVIRONMENT="production",
                IDENTITY_PLATFORM_ALLOWED_ORGS="theiconic.com.au",
                CORS_ORIGINS="https://app.theiconic.com.au, *",
            )

    def test_production_rejects_wildcard_in_json_array(self):
        """In production, wildcard '*' in JSON array must raise ValueError."""
        with pytest.raises(
            ValueError, match="(?i)wildcard.*disallowed|disallowed.*wildcard"
        ):
            ConfigService(
                PROJECT_ID="test-proj",
                ENVIRONMENT="production",
                IDENTITY_PLATFORM_ALLOWED_ORGS="theiconic.com.au",
                CORS_ORIGINS='["https://app.theiconic.com.au", "*"]',
            )

    def test_production_rejects_empty_origins_and_empty_frontend_url(self):
        """In production, if neither CORS_ORIGINS nor FRONTEND_URL is set, must raise ValueError."""
        with pytest.raises(
            ValueError, match="(?i)CORS_ORIGINS or FRONTEND_URL must not be empty"
        ):
            ConfigService(
                PROJECT_ID="test-proj",
                ENVIRONMENT="production",
                IDENTITY_PLATFORM_ALLOWED_ORGS="theiconic.com.au",
                CORS_ORIGINS="",
                FRONTEND_URL="",
            )

    def test_development_allows_wildcard(self):
        """In development/local mode, wildcard origin does NOT raise ValueError."""
        cfg = ConfigService(
            PROJECT_ID="test-proj",
            ENVIRONMENT="development",
            CORS_ORIGINS="*",
        )
        assert cfg.CORS_ORIGINS_LIST == ["*"]

    def test_local_default_origin_is_localhost(self):
        """Default local configuration includes localhost:4200."""
        cfg = ConfigService(
            PROJECT_ID="test-proj",
            ENVIRONMENT="local",
        )
        assert "http://localhost:4200" in cfg.CORS_ORIGINS_LIST
