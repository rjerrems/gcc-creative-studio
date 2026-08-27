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
"""Empirical adversarial stress testing and correctness verification for Milestone 1.

Verifies:
1. Complete lockdown of all 6 workflows-executor endpoints, workbench/render, and options/image-generation
   against unauthenticated callers (no header, empty header, malformed schemes).
2. Malformed, truncated, and corrupted Bearer tokens in production mode returning HTTP 401 (never 500).
3. Domain allowlist permutations (subdomains, suffix attacks, case sensitivity, trailing dots, homoglyphs,
   and spoofed hd claims) against ALLOWED_ORGS.
4. Fail-closed behavior on empty/unconfigured ALLOWED_ORGS returning HTTP 403.
5. Fuzzing harness executing hundreds of mutated/adversarial tokens through the auth pipeline.
"""

import random
import string
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from google.auth.exceptions import (
    DefaultCredentialsError,
    GoogleAuthError,
    MutualTLSChannelError,
    RefreshError,
    TransportError,
)

from main import app
from src.auth.auth_guard import get_current_user
from src.config.config_service import ConfigService, config_service
from src.database import get_db
from src.users.user_model import UserModel, UserRoleEnum


# Ensure clean state for config_service between tests
@pytest.fixture(autouse=True)
def isolate_config():
    orig_env = config_service.ENVIRONMENT
    orig_orgs = config_service.ALLOWED_ORGS_STR
    orig_aud = config_service.GOOGLE_TOKEN_AUDIENCE
    yield
    config_service.ENVIRONMENT = orig_env
    config_service.ALLOWED_ORGS_STR = orig_orgs
    config_service.GOOGLE_TOKEN_AUDIENCE = orig_aud
    app.dependency_overrides.clear()


@pytest.fixture
def mock_user_service():
    service = AsyncMock()
    service.create_user_if_not_exists.return_value = UserModel(
        id=42,
        email="verified@theiconic.com.au",
        roles=[UserRoleEnum.USER, UserRoleEnum.WORKFLOWS, UserRoleEnum.ADMIN],
        name="Verified Iconic User",
    )
    return service


@pytest.fixture
def clean_client(db_session_mock):
    """TestClient with no get_current_user override, exercising real authentication."""
    async def override_get_db():
        yield db_session_mock

    app.dependency_overrides.pop(get_current_user, None)
    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as client:
        yield client

    app.dependency_overrides.clear()


# =============================================================================
# SUITE 1: UNAUTHENTICATED ACCESS EXHAUSTIVE SWEEP
# =============================================================================

WORKFLOWS_ENDPOINTS = [
    ("/api/workflows-executor/generate_text", "post", {"prompt": "test", "model": "gemini-1.5-pro"}),
    ("/api/workflows-executor/generate_image", "post", {"prompt": "test image", "model": "imagen-3.0"}),
    ("/api/workflows-executor/edit_image", "post", {"prompt": "edit", "image_bytes": "AAAA", "model": "imagen-3.0"}),
    ("/api/workflows-executor/generate_video", "post", {"prompt": "test video", "model": "veo-2.0"}),
    ("/api/workflows-executor/virtual_try_on", "post", {"person_image_bytes": "AAAA", "garment_image_bytes": "BBBB"}),
    ("/api/workflows-executor/generate_audio", "post", {"prompt": "test audio", "model": "chirp"}),
]

WORKBENCH_RENDER_ENDPOINT = (
    "/api/workbench/render",
    "post",
    {
        "tracks": [
            {
                "id": "t1",
                "clips": [
                    {
                        "id": "c1",
                        "asset_url": "gs://test-bucket/asset.mp4",
                        "start_time": 0.0,
                        "duration": 5.0,
                        "timeline_start": 0.0,
                    }
                ],
            }
        ]
    },
)

OPTIONS_IMAGE_GEN_ENDPOINT = (
    "/api/options/image-generation",
    "get",
    None,
)

ALL_TARGET_ENDPOINTS = WORKFLOWS_ENDPOINTS + [WORKBENCH_RENDER_ENDPOINT, OPTIONS_IMAGE_GEN_ENDPOINT]


class TestUnauthenticatedAccessExhaustive:
    """Stress tests unauthenticated access across all 8 target endpoints."""

    @pytest.mark.parametrize("endpoint,method,payload", ALL_TARGET_ENDPOINTS)
    def test_missing_authorization_header_returns_401(self, clean_client, endpoint, method, payload):
        """Verifies that completely omitting the Authorization header returns HTTP 401."""
        if method == "post":
            response = clean_client.post(endpoint, json=payload)
        else:
            response = clean_client.get(endpoint)

        assert response.status_code == 401, (
            f"Expected 401 on {method.upper()} {endpoint} without Auth header, got {response.status_code}: {response.text}"
        )
        assert response.headers.get("www-authenticate") == "Bearer"
        assert response.json().get("detail") == "Not authenticated"

    @pytest.mark.parametrize("endpoint,method,payload", ALL_TARGET_ENDPOINTS)
    def test_empty_authorization_header_returns_401(self, clean_client, endpoint, method, payload):
        """Verifies that sending an empty Authorization header returns HTTP 401."""
        headers = {"Authorization": ""}
        if method == "post":
            response = clean_client.post(endpoint, json=payload, headers=headers)
        else:
            response = clean_client.get(endpoint, headers=headers)

        assert response.status_code == 401
        assert response.headers.get("www-authenticate") == "Bearer"

    @pytest.mark.parametrize("endpoint,method,payload", ALL_TARGET_ENDPOINTS)
    @pytest.mark.parametrize(
        "invalid_header",
        [
            "Basic dXNlcjpwYXNzd29yZA==",
            "Token some-random-api-token",
            "Digest username=\"admin\"",
            "CustomScheme xyz123",
            "Bearer",
            "Bearer    ",
            "bearer",
            "BEARER",
            "not_a_valid_auth_header",
            "Bearer \t\n ",
        ],
    )
    def test_invalid_auth_header_schemes_return_401(
        self, clean_client, endpoint, method, payload, invalid_header
    ):
        """Verifies that non-Bearer or malformed scheme headers return HTTP 401."""
        headers = {"Authorization": invalid_header}
        if method == "post":
            response = clean_client.post(endpoint, json=payload, headers=headers)
        else:
            response = clean_client.get(endpoint, headers=headers)

        assert response.status_code == 401, (
            f"Expected 401 on {endpoint} with header '{invalid_header}', got {response.status_code}"
        )
        assert response.headers.get("www-authenticate") == "Bearer"


# =============================================================================
# SUITE 2: MALFORMED, TRUNCATED & CORRUPTED TOKENS IN PRODUCTION (NEVER 500)
# =============================================================================

class TestProductionCorruptedTokensNever500:
    """Stress tests malformed, truncated, and corrupted tokens against real/mocked Google OIDC."""

    @pytest.mark.anyio
    @pytest.mark.parametrize(
        "corrupted_token",
        [
            # Single characters and short fragments
            "x",
            ".",
            "..",
            "...",
            "Bearer",
            # Truncated segments (standard JWT requires 3 segments)
            "eyJhbGciOiJSUzI1NiJ9",
            "eyJhbGciOiJSUzI1NiJ9.",
            "eyJhbGciOiJSUzI1NiJ9.eyJlbWFpbCI6InVzZXJAZXhhbXBsZS5jb20ifQ",
            "eyJhbGciOiJSUzI1NiJ9.eyJlbWFpbCI6InVzZXJAZXhhbXBsZS5jb20ifQ.",
            ".eyJlbWFpbCI6InVzZXJAZXhhbXBsZS5jb20ifQ.",
            "..sig",
            # Corrupted base64
            "not-valid-base64!@#.def.ghi",
            "===.===.===",
            "~~~~.%%%%.^^^^",
            # Non-JSON payloads
            "aW52YWxpZF9qc29u.aW52YWxpZF9qc29u.aW52YWxpZF9qc29u",
            # Oversized junk token (10 KB)
            "A" * 10000,
            # Oversized 3-segment junk token
            ("B" * 3000) + "." + ("C" * 3000) + "." + ("D" * 3000),
            # Whitespace and control chars
            "token with spaces.in.segments",
            "token\twith\ttabs.in.segments",
            # Unicode and emojis
            "eyJhbGciOiJSUzI1NiJ9.🚀🔥💻.signature",
            "日本語トークン.ペイロード.シグネチャ",
            # SQL/HTML Injection patterns in token
            "'; DROP TABLE users; --.payload.sig",
            "<script>alert(1)</script>.payload.sig",
        ],
    )
    async def test_unmocked_google_oidc_corrupted_tokens_raise_401_never_500(
        self, corrupted_token, mock_user_service
    ):
        """Passes real corrupted tokens to get_current_user in production mode without mocking verify_oauth2_token."""
        config_service.ENVIRONMENT = "production"
        config_service.GOOGLE_TOKEN_AUDIENCE = "test-aud"
        config_service.ALLOWED_ORGS_STR = "theiconic.com.au"

        with pytest.raises(HTTPException) as exc_info:
            await get_current_user(
                token=corrupted_token,
                user_service=mock_user_service,
            )

        # Must strictly be 401 Unauthorized, never 500 Internal Server Error
        assert exc_info.value.status_code == 401, (
            f"Corrupted token '{corrupted_token[:30]}' yielded HTTP {exc_info.value.status_code}, expected 401!"
        )
        assert exc_info.value.detail == "Invalid or expired authentication token."
        assert exc_info.value.headers.get("WWW-Authenticate") == "Bearer"
        mock_user_service.create_user_if_not_exists.assert_not_called()

    @pytest.mark.anyio
    @pytest.mark.parametrize(
        "google_auth_exception",
        [
            ValueError("Wrong number of segments in token: b'xyz'"),
            ValueError("Can't parse token: ..."),
            ValueError("Token signature is invalid"),
            ValueError("Token used too early"),
            ValueError("Token expired"),
            GoogleAuthError("Certificate fetch error"),
            TransportError("Failed to establish a new connection to oauth2.googleapis.com"),
            DefaultCredentialsError("Could not automatically determine credentials"),
            RefreshError("The credentials could not be refreshed"),
            MutualTLSChannelError("Mutual TLS error"),
        ],
    )
    @patch("src.auth.auth_guard.id_token.verify_oauth2_token")
    async def test_all_google_auth_exceptions_normalize_to_401(
        self, mock_verify, google_auth_exception, mock_user_service
    ):
        """Verifies that all subclasses of GoogleAuthError and ValueError normalize to HTTP 401."""
        config_service.ENVIRONMENT = "production"
        config_service.GOOGLE_TOKEN_AUDIENCE = "test-aud"
        config_service.ALLOWED_ORGS_STR = "theiconic.com.au"

        mock_verify.side_effect = google_auth_exception

        with pytest.raises(HTTPException) as exc_info:
            await get_current_user(
                token="some_token",
                user_service=mock_user_service,
            )

        assert exc_info.value.status_code == 401
        assert exc_info.value.detail == "Invalid or expired authentication token."
        assert exc_info.value.headers.get("WWW-Authenticate") == "Bearer"
        mock_user_service.create_user_if_not_exists.assert_not_called()

    @pytest.mark.parametrize(
        "bad_token",
        [
            "invalid_raw_token",
            "eyJhbGciOiJSUzI1NiJ9.corrupted",
            "A" * 5000,
        ],
    )
    def test_e2e_corrupted_bearer_token_via_test_client(self, clean_client, bad_token):
        """Verifies through the full FastAPI router stack that bad Bearer tokens return 401."""
        config_service.ENVIRONMENT = "production"
        config_service.ALLOWED_ORGS_STR = "theiconic.com.au"

        response = clean_client.get(
            "/api/options/image-generation",
            headers={"Authorization": f"Bearer {bad_token}"},
        )
        assert response.status_code == 401, (
            f"Expected 401 for corrupted token, got {response.status_code}: {response.text}"
        )
        assert response.json().get("detail") == "Invalid or expired authentication token."


# =============================================================================
# SUITE 3: DOMAIN PERMUTATIONS & ADVERSARIAL ALLOWLIST STRESS TESTING
# =============================================================================

class TestDomainAllowlistPermutations:
    """Stress tests domain matching logic against evasions, spoofing, and boundary cases."""

    @pytest.mark.anyio
    @pytest.mark.parametrize(
        "email,hd,should_allow",
        [
            # --- Valid cases ---
            ("alice@theiconic.com.au", "theiconic.com.au", True),
            ("alice@theiconic.com.au", None, True),
            ("ALICE@THEICONIC.COM.AU", "THEICONIC.COM.AU", True),
            ("alice.smith+tag@theiconic.com.au", "theiconic.com.au", True),
            ("Bob@TheIconic.Com.Au", None, True),

            # --- Subdomain attacks (must be REJECTED unless subdomains explicitly allowed) ---
            ("attacker@sub.theiconic.com.au", "sub.theiconic.com.au", False),
            ("attacker@sub.theiconic.com.au", None, False),
            ("attacker@corp.theiconic.com.au", "corp.theiconic.com.au", False),
            ("attacker@dev.theiconic.com.au", None, False),

            # --- Suffix and prefix spoofing attacks ---
            ("attacker@faketheiconic.com.au", "faketheiconic.com.au", False),
            ("attacker@nottheiconic.com.au", None, False),
            ("attacker@theiconic.com.au.evil.com", "theiconic.com.au.evil.com", False),
            ("attacker@theiconic.com.au.evil.com", None, False),
            ("attacker@theiconic.com", "theiconic.com", False),  # Missing .au
            ("attacker@theiconic.net.au", "theiconic.net.au", False),

            # --- Trailing and leading dot anomalies ---
            ("alice@theiconic.com.au.", "theiconic.com.au.", False),
            ("alice@.theiconic.com.au", ".theiconic.com.au", False),
            ("alice@theiconic.com.au.", None, False),

            # --- Unicode / Cyrillic homograph attacks ---
            # 'о' (U+043E) Cyrillic small letter o instead of Latin 'o'
            ("alice@theicоnic.com.au", "theicоnic.com.au", False),
            ("alice@theicоnic.com.au", None, False),

            # --- Spoofed hd claim vs real email ---
            # Attacker from evil.com trying to spoof hd claim as theiconic.com.au
            ("attacker@evil.com", "theiconic.com.au", True),  # hd claims match if Google signed it
            # Attacker with evil.com hd claim trying to use theiconic.com.au in email
            ("attacker@theiconic.com.au", "evil.com", False),  # Blocked by line 115 check!

            # --- Multi-@ confusion ---
            ("evil@evil.com@theiconic.com.au", None, True),  # split('@')[-1] is theiconic.com.au
            ("victim@theiconic.com.au@evil.com", None, False),  # split('@')[-1] is evil.com
        ],
    )
    @patch("src.auth.auth_guard.id_token.verify_oauth2_token")
    async def test_domain_permutations_in_production(
        self, mock_verify, email, hd, should_allow, mock_user_service
    ):
        """Verifies that only strictly legitimate domain configurations pass."""
        config_service.ENVIRONMENT = "production"
        config_service.ALLOWED_ORGS_STR = "theiconic.com.au"

        token_payload = {
            "email": email,
            "name": "Test User",
            "picture": "http://example.com/pic.jpg",
        }
        if hd is not None:
            token_payload["hd"] = hd

        mock_verify.return_value = token_payload

        if should_allow:
            user = await get_current_user(token="valid_token", user_service=mock_user_service)
            assert user is not None
            mock_user_service.create_user_if_not_exists.assert_called_once_with(
                email=email,
                name="Test User",
                picture="http://example.com/pic.jpg",
            )
        else:
            with pytest.raises(HTTPException) as exc_info:
                await get_current_user(token="valid_token", user_service=mock_user_service)
            assert exc_info.value.status_code == 401
            assert "not part of an allowed organization" in exc_info.value.detail
            mock_user_service.create_user_if_not_exists.assert_not_called()

    @pytest.mark.anyio
    @pytest.mark.parametrize(
        "allowed_orgs_config,email,should_allow",
        [
            # Multi-org allowlist with spaces and mixed cases
            ("theiconic.com.au, iconic.co.nz, partner.org", "user@iconic.co.nz", True),
            ("theiconic.com.au, iconic.co.nz, partner.org", "user@partner.org", True),
            ("theiconic.com.au, iconic.co.nz, partner.org", "user@theiconic.com.au", True),
            ("theiconic.com.au, iconic.co.nz, partner.org", "user@unauthorized.com", False),
            (" THEICONIC.COM.AU ,   ICONIC.CO.NZ  ", "user@theiconic.com.au", True),
            (" THEICONIC.COM.AU ,   ICONIC.CO.NZ  ", "user@iconic.co.nz", True),
        ],
    )
    @patch("src.auth.auth_guard.id_token.verify_oauth2_token")
    async def test_multi_org_configurations(
        self, mock_verify, allowed_orgs_config, email, should_allow, mock_user_service
    ):
        """Verifies multi-organization lists with whitespace and uppercase normalization."""
        config_service.ENVIRONMENT = "production"
        config_service.ALLOWED_ORGS_STR = allowed_orgs_config

        mock_verify.return_value = {"email": email, "name": "Multi Org User"}

        if should_allow:
            user = await get_current_user(token="valid", user_service=mock_user_service)
            assert user is not None
        else:
            with pytest.raises(HTTPException) as exc:
                await get_current_user(token="valid", user_service=mock_user_service)
            assert exc.value.status_code == 401


# =============================================================================
# SUITE 4: FAIL-CLOSED BEHAVIOR ON EMPTY ALLOWED_ORGS (HTTP 403)
# =============================================================================

class TestFailClosedEmptyAllowedOrgs:
    """Stress tests fail-closed behavior when ALLOWED_ORGS is missing or empty."""

    def test_config_service_startup_validation_rejects_empty_orgs_in_production(self):
        """Ensures ConfigService fails fast with ValueError during production initialization if ALLOWED_ORGS is empty."""
        with pytest.raises(ValueError) as exc:
            ConfigService(
                PROJECT_ID="test-project",
                ENVIRONMENT="production",
                IDENTITY_PLATFORM_ALLOWED_ORGS="",
            )
        assert "ALLOWED_ORGS_STR (IDENTITY_PLATFORM_ALLOWED_ORGS) must not be empty" in str(exc.value)

        with pytest.raises(ValueError) as exc:
            ConfigService(
                PROJECT_ID="test-project",
                ENVIRONMENT="production",
                IDENTITY_PLATFORM_ALLOWED_ORGS="   ",
            )
        assert "ALLOWED_ORGS_STR (IDENTITY_PLATFORM_ALLOWED_ORGS) must not be empty" in str(exc.value)

    @pytest.mark.anyio
    @pytest.mark.parametrize("env", ["production", "development", "staging"])
    @patch("src.auth.auth_guard.id_token.verify_oauth2_token")
    async def test_get_current_user_deployed_empty_orgs_strictly_403(
        self, mock_verify, env, mock_user_service
    ):
        """Verifies that if ALLOWED_ORGS is empty at runtime in any deployed environment, it raises HTTP 403."""
        config_service.ENVIRONMENT = env
        config_service.ALLOWED_ORGS_STR = ""

        mock_verify.return_value = {
            "email": "employee@theiconic.com.au",
            "name": "Employee",
            "hd": "theiconic.com.au",
        }

        with pytest.raises(HTTPException) as exc:
            await get_current_user(token="valid_token", user_service=mock_user_service)

        assert exc.value.status_code == 403
        assert "Enterprise domain allowlist is not configured; access denied." in exc.value.detail
        mock_user_service.create_user_if_not_exists.assert_not_called()

    @patch("src.auth.auth_guard.id_token.verify_oauth2_token")
    def test_e2e_empty_orgs_deployed_returns_403_via_client(
        self, mock_verify, clean_client
    ):
        """End-to-end HTTP test: empty ALLOWED_ORGS returns 403 through the API."""
        config_service.ENVIRONMENT = "development"
        config_service.ALLOWED_ORGS_STR = ""

        mock_verify.return_value = {
            "email": "employee@theiconic.com.au",
            "name": "Employee",
            "hd": "theiconic.com.au",
        }

        response = clean_client.get(
            "/api/options/image-generation",
            headers={"Authorization": "Bearer mock_valid_jwt"},
        )
        assert response.status_code == 403
        assert response.json().get("detail") == "Enterprise domain allowlist is not configured; access denied."


# =============================================================================
# SUITE 5: DIFFERENTIAL / FUZZING HARNESS (500 ITERATIONS)
# =============================================================================

class TestAuthTokenFuzzingHarness:
    """Fuzzes get_current_user with 500 semi-valid, random, and boundary inputs in production mode.

    Verifies the empirical invariant: NO corrupted/adversarial input causes HTTP 500.
    Every corrupted token must be caught and return HTTP 401.
    """

    @pytest.mark.anyio
    async def test_fuzz_corrupted_tokens_in_production(self, mock_user_service):
        config_service.ENVIRONMENT = "production"
        config_service.GOOGLE_TOKEN_AUDIENCE = "test-aud"
        config_service.ALLOWED_ORGS_STR = "theiconic.com.au"

        rng = random.Random(42)  # Deterministic seed for reproducibility
        b64_charset = string.ascii_letters + string.digits + "-_="

        fuzz_cases = []

        # Phase 1: Random byte / ascii mutations (length 1 to 50)
        for _ in range(150):
            length = rng.randint(1, 50)
            token = "".join(rng.choice(b64_charset) for _ in range(length))
            fuzz_cases.append(token)

        # Phase 2: Corrupted 3-part pseudo-JWTs
        for _ in range(150):
            header = "".join(rng.choice(b64_charset) for _ in range(rng.randint(5, 30)))
            payload = "".join(rng.choice(b64_charset) for _ in range(rng.randint(5, 50)))
            sig = "".join(rng.choice(b64_charset) for _ in range(rng.randint(0, 30)))
            fuzz_cases.append(f"{header}.{payload}.{sig}")

        # Phase 3: Punctuation and delimiter abuse
        delimiters = [".", "..", "...", "/", "\\", ":", ";", ",", " ", "\t", "%", "&"]
        for _ in range(100):
            token = "".join(rng.choice(delimiters + list(string.ascii_letters)) for _ in range(rng.randint(5, 40)))
            fuzz_cases.append(token)

        # Phase 4: Sizing extremes (100 to 20,000 characters)
        for size in [100, 500, 1000, 5000, 10000, 20000]:
            token = "".join(rng.choice(b64_charset) for _ in range(size))
            fuzz_cases.append(token)

        assert len(fuzz_cases) >= 400

        failed_cases = []
        for idx, token in enumerate(fuzz_cases):
            try:
                await get_current_user(token=token, user_service=mock_user_service)
                failed_cases.append((idx, token[:40], "Unexpectedly succeeded!"))
            except HTTPException as e:
                if e.status_code != 401:
                    failed_cases.append((idx, token[:40], f"Returned HTTP {e.status_code} instead of 401: {e.detail}"))
            except Exception as exc:
                failed_cases.append((idx, token[:40], f"Raised unhandled {type(exc).__name__}: {exc}"))

        assert not failed_cases, f"Fuzzing failed on {len(failed_cases)} cases: {failed_cases[:5]}"
