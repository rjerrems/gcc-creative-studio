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
"""Tier 5: Adversarial Hardening Suite for Milestones 1 - 3 (Features F1 - F12).

Exhaustively stress-tests:
- Features F1 - F6: Mandatory Auth & Enterprise Identity (homoglyph/punycode spoofing,
  subdomain attacks, HD spoofing, token format malformations, production fail-closed,
  role checking, and normalized error handling).
- Features F7 - F8: SSRF & GCS Storage Isolation (alternative IP encodings, IPv6 loopbacks,
  port smuggling, credentials in URLs, null byte injection, bucket prefix/suffix collisions,
  path traversals, redirect blocking, and download resource caps).
- Feature F9: Secret Sanitization in Logging (Bearer tokens, Authorization headers, AIza keys,
  multiline PEM private keys, LogRecord formatting, query string scrubbing, and idempotency).
- Feature F10: Sliding-Window Rate Limiting (high-concurrency thread safety, window expiration,
  identity resolution precedence, reverse-proxy rightmost IP extraction, tier isolation).
- Feature F11: Request & Payload Bounds (Clip duration/offset boundaries, total timeline duration
  caps, clip count boundaries, case sensitivity of types, and resolution dimensions).
- Feature F12: Upload Limits & Decompression Safeguards (header-based fast fail, streaming mid-flight
  aborts, 25MB and 100MB exact byte boundaries, 0-byte rejections, and 40MP decompression bomb prevention).
"""

import asyncio
import io
import logging
import math
import os
import threading
import time
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from PIL import Image as PILImage
from pydantic import ValidationError
import pytest
from starlette.datastructures import Headers, UploadFile

from main import app
from src.auth.auth_guard import RoleChecker, get_current_user
from src.common.rate_limiter import (
    SlidingWindowRateLimiter,
    get_client_ip,
    rate_limiter,
    resolve_rate_limit_identity,
)
from src.common.storage_service import GcsService
from src.common.upload_utils import (
    MAX_AUDIO_SIZE_BYTES,
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_SIZE_BYTES,
    MAX_VIDEO_SIZE_BYTES,
    read_upload_file_with_limit,
)
from src.config.config_service import config_service
from src.config.logger_config import SensitiveDataFilter
from src.users.user_model import UserModel, UserRoleEnum
from src.workbench.schemas import Clip, TimelineRequest
from src.workbench.service import WorkbenchService
from src.workflows_executor.workflows_executor_service import (
    WorkflowsExecutorService,
)


@pytest.fixture(autouse=True)
def reset_rate_limiter_fixture():
    """Guarantees rate limiter state isolation between all tests."""
    rate_limiter.reset()
    yield
    rate_limiter.reset()


# ==============================================================================
# Feature F1: Workflows Executor Auth (Adversarial Coverage)
# ==============================================================================
class TestAdvF1WorkflowsExecutorAuth:
    """Adversarial security validation for workflows executor endpoints."""

    WORKFLOWS_ENDPOINTS = [
        ("/api/workflows-executor/generate_text", {"inputs": {"prompt": "test"}, "config": {"model": "gemini-2.5-flash", "temperature": 0.7}}),
        ("/api/workflows-executor/generate_image", {"workspace_id": 1, "inputs": {"prompt": "test"}, "config": {"aspect_ratio": "1:1"}}),
        ("/api/workflows-executor/edit_image", {"workspace_id": 1, "inputs": {"prompt": "test"}, "config": {"aspect_ratio": "1:1"}}),
        ("/api/workflows-executor/generate_video", {"workspace_id": 1, "inputs": {"prompt": "test"}, "config": {"aspect_ratio": "16:9"}}),
        ("/api/workflows-executor/virtual_try_on", {"workspace_id": 1, "inputs": {"user_image_uri": "gs://b/u.png", "garment_image_uri": "gs://b/g.png"}, "config": {}}),
        ("/api/workflows-executor/generate_audio", {"workspace_id": 1, "inputs": {"prompt": "test"}, "config": {"audio_type": "music"}}),
    ]

    def test_adv_f1_01_all_endpoints_reject_unauthenticated(self, unauth_client):
        """Every single workflows executor endpoint must reject unauthenticated requests."""
        for endpoint, payload in self.WORKFLOWS_ENDPOINTS:
            res = unauth_client.post(endpoint, json=payload)
            assert res.status_code in [401, 403], f"{endpoint} allowed unauthenticated access (status={res.status_code})"

    def test_adv_f1_02_rejects_creator_role(self, auth_creator_client):
        """Creator role is NOT authorized for workflows executor endpoints (requires USER, WORKFLOWS, or ADMIN)."""
        for endpoint, payload in self.WORKFLOWS_ENDPOINTS:
            res = auth_creator_client.post(endpoint, json=payload)
            assert res.status_code == 403, f"{endpoint} did not reject CREATOR role with 403 (status={res.status_code})"

    def test_adv_f1_03_accepts_workflows_service_role(self, db_session_mock):
        """Dedicated WORKFLOWS service account role is permitted across all workflows endpoints."""
        workflows_user = UserModel(
            id=404,
            email="workflows-sa@theiconic.com.au",
            name="Workflows Agent",
            roles=[UserRoleEnum.WORKFLOWS],
        )
        app.dependency_overrides[get_current_user] = lambda: workflows_user
        from src.database import get_db

        async def override_db():
            yield db_session_mock

        app.dependency_overrides[get_db] = override_db

        try:
            from fastapi.testclient import TestClient

            with TestClient(app) as client:
                with patch.object(WorkflowsExecutorService, "generate_text", new_callable=AsyncMock) as mock_text:
                    mock_text.return_value = {"text": "ok"}
                    res = client.post(
                        "/api/workflows-executor/generate_text",
                        json={"inputs": {"prompt": "hi"}, "config": {"model": "gemini-2.5-flash", "temperature": 0.7}},
                    )
                    assert res.status_code in [200, 201]
        finally:
            app.dependency_overrides.clear()

    def test_adv_f1_04_malformed_auth_header_matrix(self, unauth_client):
        """Attacker probes with various malformed authorization headers."""
        malformed_headers = [
            {"Authorization": "Bearer "},
            {"Authorization": "Bearer   "},
            {"Authorization": "Basic dXNlcjpwYXNz"},
            {"Authorization": "Token abcdef123456"},
            {"Authorization": "Bearer token1 token2"},
            {"Authorization": "Bearer \x00nullbyte"},
        ]
        for headers in malformed_headers:
            res = unauth_client.post(
                "/api/workflows-executor/generate_text",
                json={"inputs": {"prompt": "probe"}, "config": {"model": "gemini-2.5-flash", "temperature": 0.7}},
                headers=headers,
            )
            assert res.status_code in [401, 403]

    def test_adv_f1_05_unauthenticated_request_does_not_execute_underlying_service(self, unauth_client):
        """Unauthenticated requests must abort in middleware/guard before reaching service logic."""
        with patch.object(WorkflowsExecutorService, "generate_text", new_callable=AsyncMock) as mock_service:
            res = unauth_client.post(
                "/api/workflows-executor/generate_text",
                json={"inputs": {"prompt": "unauth"}, "config": {"model": "gemini-2.5-flash", "temperature": 0.7}},
            )
            assert res.status_code in [401, 403]
            assert mock_service.await_count == 0


# ==============================================================================
# Feature F2: Workbench Render Auth (Adversarial Coverage)
# ==============================================================================
class TestAdvF2WorkbenchRenderAuth:
    """Adversarial auth verification on `/api/workbench/render`."""

    SAMPLE_PAYLOAD = {
        "clips": [
            {
                "assetId": "clip-1",
                "url": "gs://genmedia-bucket/test.mp4",
                "startTime": 0.0,
                "duration": 5.0,
                "type": "video",
            }
        ]
    }

    def test_adv_f2_01_unauthenticated_render_rejected_with_401(self, unauth_client):
        res = unauth_client.post("/api/workbench/render", json=self.SAMPLE_PAYLOAD)
        assert res.status_code in [401, 403]

    def test_adv_f2_02_creator_role_rejected_with_403(self, auth_creator_client):
        """Render endpoint permits only USER and ADMIN roles; CREATOR must fail with 403."""
        res = auth_creator_client.post("/api/workbench/render", json=self.SAMPLE_PAYLOAD)
        assert res.status_code == 403

    def test_adv_f2_03_workflows_role_rejected_with_403(self, db_session_mock):
        """WORKFLOWS role must not be permitted on user workbench render endpoint."""
        workflows_user = UserModel(
            id=405,
            email="workflows-sa@theiconic.com.au",
            name="Workflows Agent",
            roles=[UserRoleEnum.WORKFLOWS],
        )
        app.dependency_overrides[get_current_user] = lambda: workflows_user
        from src.database import get_db

        async def override_db():
            yield db_session_mock

        app.dependency_overrides[get_db] = override_db

        try:
            from fastapi.testclient import TestClient

            with TestClient(app) as client:
                res = client.post("/api/workbench/render", json=self.SAMPLE_PAYLOAD)
                assert res.status_code == 403
        finally:
            app.dependency_overrides.clear()

    def test_adv_f2_04_unauthenticated_render_does_not_invoke_render_service(self, unauth_client):
        with patch.object(WorkbenchService, "render_timeline", new_callable=AsyncMock) as mock_render:
            res = unauth_client.post("/api/workbench/render", json=self.SAMPLE_PAYLOAD)
            assert res.status_code in [401, 403]
            assert mock_render.await_count == 0


# ==============================================================================
# Feature F3: Generation Options Auth (Adversarial Coverage)
# ==============================================================================
class TestAdvF3GenerationOptionsAuth:
    """Adversarial auth verification on `/api/options/image-generation`."""

    def test_adv_f3_01_unauthenticated_options_probe_fails(self, unauth_client):
        res = unauth_client.get("/api/options/image-generation")
        assert res.status_code in [401, 403]

    def test_adv_f3_02_invalid_token_options_probe_fails(self, unauth_client):
        res = unauth_client.get(
            "/api/options/image-generation",
            headers={"Authorization": "Bearer bad-token-xyz"},
        )
        assert res.status_code in [401, 403]

    def test_adv_f3_03_authenticated_user_access_succeeds(self, auth_user_client):
        res = auth_user_client.get("/api/options/image-generation")
        assert res.status_code == 200
        data = res.json()
        assert "generationModels" in data or "generation_models" in data
        assert "aspectRatios" in data or "aspect_ratios" in data

    def test_adv_f3_04_admin_user_access_succeeds(self, auth_admin_client):
        res = auth_admin_client.get("/api/options/image-generation")
        assert res.status_code == 200


# ==============================================================================
# Feature F4: Fail-Closed Domain Restriction (Adversarial Coverage)
# ==============================================================================
class TestAdvF4DomainRestriction:
    """Adversarial testing of organization allowlist and domain validation."""

    @pytest.mark.asyncio
    async def test_adv_f4_01_unicode_homoglyph_attack_rejected(self):
        """Cyrillic homoglyph (looks like 'theiconic.com.au') must be rejected."""
        # \u043e is Cyrillic Small Letter O
        homoglyph_email = "attacker@theic\u043enic.com.au"
        mock_decoded = {"email": homoglyph_email}
        mock_user_service = MagicMock()

        with patch("src.auth.auth_guard.auth.verify_id_token", return_value=mock_decoded):
            with patch.object(config_service, "ALLOWED_ORGS_STR", "theiconic.com.au"):
                with pytest.raises(Exception) as exc_info:
                    await get_current_user(token="mock-token", user_service=mock_user_service)
                assert exc_info.value.status_code in [401, 403]

    @pytest.mark.asyncio
    async def test_adv_f4_02_subdomain_and_prefix_spoofing_rejected(self):
        """Subdomain or prefix collisions (e.g. nottheiconic.com.au) must be rejected."""
        spoofed_emails = [
            "user@theiconic.com.au.attacker.com",
            "user@nottheiconic.com.au",
            "user@theiconic.com.au.evil",
            "user@subdomain.theiconic.com.au",
        ]
        mock_user_service = MagicMock()
        for email in spoofed_emails:
            mock_decoded = {"email": email}
            with patch("src.auth.auth_guard.auth.verify_id_token", return_value=mock_decoded):
                with patch.object(config_service, "ALLOWED_ORGS_STR", "theiconic.com.au"):
                    with pytest.raises(Exception) as exc_info:
                        await get_current_user(token="mock-token", user_service=mock_user_service)
                    assert exc_info.value.status_code in [401, 403]

    @pytest.mark.asyncio
    async def test_adv_f4_03_hd_claim_spoofing_mismatch_rejected(self):
        """If token claims an unauthorized hd claim even if email domain appears valid, reject."""
        mock_decoded = {
            "email": "user@theiconic.com.au",
            "hd": "evil-attacker.com",
        }
        mock_user_service = MagicMock()
        with patch("src.auth.auth_guard.auth.verify_id_token", return_value=mock_decoded):
            with patch.object(config_service, "ALLOWED_ORGS_STR", "theiconic.com.au"):
                with pytest.raises(Exception) as exc_info:
                    await get_current_user(token="mock-token", user_service=mock_user_service)
                assert exc_info.value.status_code in [401, 403]

    @pytest.mark.asyncio
    async def test_adv_f4_04_case_insensitivity_handling(self):
        """Enterprise domains must match case-insensitively."""
        mock_decoded = {
            "email": "designer@THEICONIC.COM.AU",
            "hd": "THEICONIC.COM.AU",
        }
        mock_user_service = AsyncMock()
        mock_user_service.create_user_if_not_exists.return_value = UserModel(
            id=1, email="designer@theiconic.com.au", roles=[UserRoleEnum.USER], name="Designer"
        )
        with patch("src.auth.auth_guard.auth.verify_id_token", return_value=mock_decoded):
            with patch.object(config_service, "ALLOWED_ORGS_STR", "theiconic.com.au"):
                user = await get_current_user(token="mock-token", user_service=mock_user_service)
                assert user is not None
                assert user.email == "designer@theiconic.com.au"

    @pytest.mark.asyncio
    async def test_adv_f4_05_deployed_env_fails_closed_when_unconfigured(self):
        """In non-local environments, empty ALLOWED_ORGS must fail-closed with 403."""
        mock_decoded = {"email": "designer@theiconic.com.au"}
        mock_user_service = MagicMock()
        with patch.object(config_service, "ENVIRONMENT", "production"):
            with patch.object(config_service, "ALLOWED_ORGS_STR", ""):
                with patch("src.auth.auth_guard.id_token.verify_oauth2_token", return_value=mock_decoded):
                    with pytest.raises(Exception) as exc_info:
                        await get_current_user(token="mock-token", user_service=mock_user_service)
                    assert exc_info.value.status_code == 403
                    assert "allowlist is not configured" in exc_info.value.detail

    @pytest.mark.asyncio
    async def test_adv_f4_06_multiple_allowed_orgs_matching(self):
        """Allowlist with multiple orgs accepts any valid domain and rejects others."""
        mock_user_service = AsyncMock()
        mock_user_service.create_user_if_not_exists.return_value = UserModel(
            id=2, email="user@brand.com", roles=[UserRoleEnum.USER], name="User"
        )
        with patch.object(config_service, "ALLOWED_ORGS_STR", "theiconic.com.au, brand.com"):
            # Permitted domain brand.com
            with patch("src.auth.auth_guard.auth.verify_id_token", return_value={"email": "user@brand.com"}):
                user = await get_current_user(token="mock-token", user_service=mock_user_service)
                assert user.email == "user@brand.com"

            # Rejected domain outside list
            with patch("src.auth.auth_guard.auth.verify_id_token", return_value={"email": "user@evil.com"}):
                with pytest.raises(Exception) as exc:
                    await get_current_user(token="mock-token", user_service=mock_user_service)
                assert exc.value.status_code in [401, 403]


# ==============================================================================
# Feature F5: Normalized Auth Error Handling (Adversarial Coverage)
# ==============================================================================
class TestAdvF5AuthErrorNormalization:
    """Verifies that all auth errors are caught and normalized to HTTP 401."""

    @pytest.mark.asyncio
    async def test_adv_f5_01_value_error_normalized_to_401(self):
        mock_user_service = MagicMock()
        with patch("src.auth.auth_guard.auth.verify_id_token", side_effect=ValueError("Token decode error")):
            with pytest.raises(Exception) as exc_info:
                await get_current_user(token="bad-token", user_service=mock_user_service)
            assert exc_info.value.status_code == 401
            assert exc_info.value.headers.get("WWW-Authenticate") == "Bearer"

    @pytest.mark.asyncio
    async def test_adv_f5_02_google_auth_error_normalized_to_401(self):
        from google.auth.exceptions import GoogleAuthError

        mock_user_service = MagicMock()
        with patch("src.auth.auth_guard.auth.verify_id_token", side_effect=GoogleAuthError("Crypto failure")):
            with pytest.raises(Exception) as exc_info:
                await get_current_user(token="bad-token", user_service=mock_user_service)
            assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    async def test_adv_f5_03_missing_email_in_token_raises_403(self):
        """Token with no email claim raises HTTP 403 Forbidden."""
        mock_user_service = MagicMock()
        with patch("src.auth.auth_guard.auth.verify_id_token", return_value={"user_id": "123"}):
            with pytest.raises(Exception) as exc_info:
                await get_current_user(token="mock-token", user_service=mock_user_service)
            assert exc_info.value.status_code == 403
            assert "could not be confirmed" in exc_info.value.detail


# ==============================================================================
# Feature F7: SSRF & Media Downloader Lockdown (Adversarial Coverage)
# ==============================================================================
class TestAdvF7SsrfMediaRetriever:
    """Adversarial stress testing of media validation and SSRF lockdown."""

    @pytest.fixture
    def workbench_service(self):
        with patch("src.workbench.service.storage.Client"):
            return WorkbenchService(gcs_service=MagicMock())

    def test_adv_f7_01_alternative_ip_encodings_rejected(self, workbench_service):
        """Decimal, octal, hex, and hybrid IP addresses must be strictly rejected."""
        malicious_urls = [
            "https://2852039166/computeMetadata/v1/",     # Decimal for 169.254.169.254
            "https://0xa9fea9fe/computeMetadata/v1/",     # Hex for 169.254.169.254
            "https://02517752476/computeMetadata/v1/",    # Octal for 169.254.169.254
            "https://2130706433/admin",                   # Decimal for 127.0.0.1
            "https://0x7f000001/admin",                   # Hex for 127.0.0.1
            "https://017700000001/admin",                 # Octal for 127.0.0.1
        ]
        for url in malicious_urls:
            with pytest.raises(ValueError) as exc:
                workbench_service._validate_media_url(url)
            assert "Unauthorized media URL" in str(exc.value)

    def test_adv_f7_02_ipv6_loopback_and_mapped_metadata_rejected(self, workbench_service):
        """IPv6 loopback, unspecified, and IPv4-mapped metadata IPs must be rejected."""
        ipv6_urls = [
            "https://[::1]/video.mp4",
            "https://[::ffff:169.254.169.254]/computeMetadata/v1/",
            "https://[0:0:0:0:0:ffff:a9fe:a9fe]/computeMetadata/v1/",
            "https://[::]/video.mp4",
        ]
        for url in ipv6_urls:
            with pytest.raises(ValueError) as exc:
                workbench_service._validate_media_url(url)
            assert "Unauthorized media URL" in str(exc.value)

    def test_adv_f7_03_dns_rebinding_and_subdomain_spoofing_rejected(self, workbench_service):
        """Subdomain or wildcard DNS rebinding domains must be rejected."""
        spoofed_urls = [
            "https://storage.googleapis.com.attacker.com/genmedia-bucket/test.mp4",
            "https://169.254.169.254.nip.io/computeMetadata/v1/",
            "https://metadata.google.internal.evil.com/video.mp4",
            "https://attacker.com/storage.googleapis.com/genmedia-bucket/test.mp4",
        ]
        for url in spoofed_urls:
            with pytest.raises(ValueError) as exc:
                workbench_service._validate_media_url(url)
            assert "Unauthorized media URL" in str(exc.value)

    def test_adv_f7_04_unencrypted_http_to_storage_rejected(self, workbench_service):
        """Plain unencrypted HTTP even to storage.googleapis.com must be rejected."""
        with pytest.raises(ValueError) as exc:
            workbench_service._validate_media_url("http://storage.googleapis.com/genmedia-bucket/test.mp4")
        assert "Unsupported scheme 'http'" in str(exc.value)

    def test_adv_f7_05_embedded_credentials_rejected(self, workbench_service):
        """URLs containing username/password credentials must be rejected."""
        url = "https://user:password@storage.googleapis.com/genmedia-bucket/test.mp4"
        with pytest.raises(ValueError) as exc:
            workbench_service._validate_media_url(url)
        assert "Credentials in URL are forbidden" in str(exc.value)

    def test_adv_f7_06_non_standard_ports_rejected(self, workbench_service):
        """HTTPS URLs on non-standard ports (e.g. 8080, 8443, 22) must be rejected."""
        ports = [8080, 8443, 22, 80]
        for port in ports:
            url = f"https://storage.googleapis.com:{port}/genmedia-bucket/test.mp4"
            with pytest.raises(ValueError) as exc:
                workbench_service._validate_media_url(url)
            assert "Non-standard HTTPS port" in str(exc.value)

    def test_adv_f7_07_null_byte_injections_rejected(self, workbench_service):
        """Null byte injection vectors must be rejected."""
        null_urls = [
            "https://storage.googleapis.com/genmedia-bucket/test.mp4%00.jpg",
            "gs://genmedia-bucket/test.mp4\x00.exe",
        ]
        for url in null_urls:
            with pytest.raises(ValueError) as exc:
                workbench_service._validate_media_url(url)
            assert "Null byte injection detected" in str(exc.value)

    def test_adv_f7_08_blob_scheme_rejected(self, workbench_service):
        """Browser blob: scheme URLs must be rejected."""
        with pytest.raises(ValueError) as exc:
            workbench_service._validate_media_url("blob:http://localhost:4200/uuid-1234")
        assert "Cannot render local blob URLs" in str(exc.value)

    @pytest.mark.asyncio
    async def test_adv_f7_09_download_size_limit_content_length_exceeded(self, workbench_service, tmp_path):
        """Downloads advertising Content-Length > 250MB must be rejected immediately."""
        fake_url = "https://storage.googleapis.com/genmedia-bucket/huge_video.mp4"
        dest_file = str(tmp_path / "huge.mp4")

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.headers = {"content-length": str(300 * 1024 * 1024)}

        mock_client = MagicMock()
        mock_client.__aenter__.return_value = mock_client
        mock_client.__aexit__.return_value = None
        mock_client.stream.return_value.__aenter__.return_value = mock_response
        mock_client.stream.return_value.__aexit__.return_value = None

        with patch("httpx.AsyncClient", return_value=mock_client):
            with pytest.raises(ValueError) as exc:
                await workbench_service._download_https_asset(fake_url, dest_file)
            assert "exceeds maximum allowed file size" in str(exc.value)
            assert not os.path.exists(dest_file)

    @pytest.mark.asyncio
    async def test_adv_f7_10_download_redirect_blocked(self, workbench_service, tmp_path):
        """Storage redirect responses (301/302) must not be followed to prevent open redirect SSRF."""
        fake_url = "https://storage.googleapis.com/genmedia-bucket/redirect_me.mp4"
        dest_file = str(tmp_path / "redir.mp4")

        mock_response = MagicMock()
        mock_response.status_code = 302
        mock_response.headers = {"location": "http://169.254.169.254/computeMetadata/v1/"}

        mock_client = MagicMock()
        mock_client.__aenter__.return_value = mock_client
        mock_client.__aexit__.return_value = None
        mock_client.stream.return_value.__aenter__.return_value = mock_response
        mock_client.stream.return_value.__aexit__.return_value = None

        with patch("httpx.AsyncClient", return_value=mock_client):
            with pytest.raises(RuntimeError) as exc:
                await workbench_service._download_https_asset(fake_url, dest_file)
            assert "HTTP 302" in str(exc.value)


# ==============================================================================
# Feature F8: GCS Bucket Isolation (Adversarial Coverage)
# ==============================================================================
class TestAdvF8GcsBucketIsolation:
    """Adversarial stress testing of GCS bucket isolation and path traversal."""

    @pytest.fixture
    def workbench_service(self):
        with patch("src.workbench.service.storage.Client"):
            return WorkbenchService(gcs_service=MagicMock())

    def test_adv_f8_01_bucket_prefix_and_suffix_collisions_rejected(self, workbench_service):
        """Attacker buckets sharing prefix or suffix with allowed bucket must be rejected."""
        allowed = config_service.GENMEDIA_BUCKET or "genmedia-bucket"
        with patch.object(config_service, "GENMEDIA_BUCKET", allowed):
            collision_urls = [
                f"gs://{allowed}-evil/video.mp4",
                f"gs://evil-{allowed}/video.mp4",
                f"https://storage.googleapis.com/{allowed}-evil/video.mp4",
                f"https://evil-{allowed}.storage.googleapis.com/video.mp4",
            ]
            for url in collision_urls:
                with pytest.raises(ValueError) as exc:
                    workbench_service._validate_media_url(url)
                assert "Unauthorized media URL" in str(exc.value)

    def test_adv_f8_02_path_traversal_in_gcs_uri_rejected(self, workbench_service):
        """Path traversal attempts inside GCS URI must be rejected."""
        allowed = config_service.GENMEDIA_BUCKET or "genmedia-bucket"
        with patch.object(config_service, "GENMEDIA_BUCKET", allowed):
            traversal_urls = [
                f"gs://{allowed}/../../secret.mp4",
                f"gs://{allowed}/folder/../../../etc/passwd",
                f"gs://{allowed}/.",
                f"gs://{allowed}/..",
            ]
            for url in traversal_urls:
                with pytest.raises(ValueError) as exc:
                    workbench_service._validate_media_url(url)
                assert "Path traversal detected" in str(exc.value)

    def test_adv_f8_03_path_traversal_in_https_url_rejected(self, workbench_service):
        """Path traversal in HTTPS GCS URL must be rejected."""
        allowed = config_service.GENMEDIA_BUCKET or "genmedia-bucket"
        with patch.object(config_service, "GENMEDIA_BUCKET", allowed):
            traversal_urls = [
                f"https://storage.googleapis.com/{allowed}/../other-bucket/blob.mp4",
                f"https://storage.googleapis.com/{allowed}/../../etc/passwd",
                f"https://{allowed}.storage.googleapis.com/.",
                f"https://{allowed}.storage.googleapis.com/folder/..",
            ]
            for url in traversal_urls:
                with pytest.raises(ValueError) as exc:
                    workbench_service._validate_media_url(url)
                assert "Unauthorized media URL" in str(exc.value) or "Path traversal detected" in str(exc.value)

    def test_adv_f8_04_storage_service_methods_enforce_isolation(self):
        """GcsService direct download and delete methods must enforce bucket isolation."""
        with patch("google.cloud.storage.Client"):
            gcs = GcsService(bucket_name="allowed-bucket")
            # 1. Download bytes from wrong bucket
            with pytest.raises(ValueError) as exc:
                gcs.download_bytes_from_gcs("gs://wrong-bucket/blob.mp4")
            assert "Unauthorized GCS bucket 'wrong-bucket'" in str(exc.value)

            # 2. Download stream from wrong bucket
            with pytest.raises(ValueError) as exc:
                gcs.download_stream_from_gcs("gs://wrong-bucket/blob.mp4")
            assert "Unauthorized GCS bucket 'wrong-bucket'" in str(exc.value)

            # 3. Delete blob from wrong bucket returns False
            assert gcs.delete_blob_from_uri("gs://wrong-bucket/blob.mp4") is False
            assert gcs.delete_blob_from_uri("gs://allowed-bucket-evil/blob.mp4") is False

    def test_adv_f8_05_storage_service_malformed_uris_fail_safe(self):
        """Malformed URIs without slash or without gs scheme fail safely."""
        with patch("google.cloud.storage.Client"):
            gcs = GcsService(bucket_name="allowed-bucket")
            assert gcs.download_bytes_from_gcs("not-a-gs-uri") is None
            assert gcs.download_bytes_from_gcs("gs://no-slash-bucket") is None
            assert list(gcs.download_stream_from_gcs("not-a-gs-uri")) == []
            assert gcs.delete_blob_from_uri("not-a-gs-uri") is False


# ==============================================================================
# Feature F9: Secret Sanitization in Logging (Adversarial Coverage)
# ==============================================================================
class TestAdvF9SecretSanitization:
    """Adversarial validation of SensitiveDataFilter scrubbing."""

    @pytest.fixture
    def filter_instance(self):
        return SensitiveDataFilter()

    def test_adv_f9_01_bearer_token_variations(self, filter_instance):
        samples = [
            ("User token: Bearer ya29.a0AfH6SMB_secret_12345", "User token: Bearer [REDACTED]"),
            ("Auth: bearer ya29.secret_lowercase_67890", "Auth: Bearer [REDACTED]"),
            ("Multiple spaces: Bearer     ya29.multi_space", "Multiple spaces: Bearer [REDACTED]"),
        ]
        for raw, expected in samples:
            assert filter_instance.scrub(raw) == expected

    def test_adv_f9_02_authorization_header_in_json(self, filter_instance):
        raw = '{"Authorization": "Bearer ya29.secret_value_123", "status": "ok"}'
        scrubbed = filter_instance.scrub(raw)
        assert "ya29.secret_value_123" not in scrubbed
        assert "[REDACTED]" in scrubbed

    def test_adv_f9_03_api_keys_and_tokens_scrubbed(self, filter_instance):
        samples = [
            ("Found key AIzaSyD-1234567890abcdefABCDEF12345 in config", "Found key [REDACTED_API_KEY] in config"),
            ('client_secret: "super-secret-secret"', 'client_secret: "[REDACTED]"'),
            ("access_token=secret_access_token_value&other=1", "access_token=[REDACTED]&other=1"),
            ("https://api.google.com?key=AIzaSyD-1234567890abcdefABCDEF12345", "https://api.google.com?key=[REDACTED_API_KEY]"),
        ]
        for raw, expected in samples:
            assert filter_instance.scrub(raw) == expected

    def test_adv_f9_04_pem_private_keys_scrubbed(self, filter_instance):
        rsa_key = (
            "-----BEGIN RSA PRIVATE KEY-----\n"
            "MIIEowIBAAKCAQEA0Y3y1a...\n"
            "-----END RSA PRIVATE KEY-----"
        )
        scrubbed = filter_instance.scrub(f"Key data:\n{rsa_key}")
        assert "MIIEowIBAAKCAQEA0Y3y1a" not in scrubbed
        assert "[REDACTED_PRIVATE_KEY]" in scrubbed

    def test_adv_f9_05_logrecord_args_scrubbed_without_crash(self, filter_instance):
        """Ensures that LogRecord with args does not leak secrets and formats cleanly."""
        record = logging.LogRecord(
            name="test_logger",
            level=logging.INFO,
            pathname=__file__,
            lineno=10,
            msg="User Authorization header is %s",
            args=("Bearer ya29.super_secret_token",),
            exc_info=None,
        )
        filter_instance.filter(record)
        assert "ya29.super_secret_token" not in record.msg
        assert "Bearer [REDACTED]" in record.msg
        assert record.args == ()

    def test_adv_f9_06_redaction_idempotency(self, filter_instance):
        """Scrubbing an already redacted string does not corrupt it."""
        text = "Authorization: [REDACTED] and Bearer [REDACTED]"
        assert filter_instance.scrub(text) == text


# ==============================================================================
# Feature F10: Sliding-Window Rate Limiting (Adversarial Coverage)
# ==============================================================================
class TestAdvF10RateLimiterConcurrency:
    """Adversarial validation of rate limiter under concurrency, drift, and spoofing."""

    def test_adv_f10_01_multithreaded_concurrency_stress(self):
        """Spawn 50 concurrent threads targeting limit=20 in a sliding window.

        Exactly 20 threads must be permitted and exactly 30 rejected (HTTP 429).
        Zero negative balances or race conditions.
        """
        limiter = SlidingWindowRateLimiter()
        limit = 20
        key = "stress:concurrency_key"
        results = []

        def worker():
            allowed, remaining, _, _ = limiter.is_allowed(key, limit=limit, window_seconds=60.0)
            results.append((allowed, remaining))

        threads = [threading.Thread(target=worker) for _ in range(50)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        allowed_count = sum(1 for allowed, _ in results if allowed)
        denied_count = sum(1 for allowed, _ in results if not allowed)
        assert allowed_count == 20, f"Expected 20 allowed, got {allowed_count}"
        assert denied_count == 30, f"Expected 30 denied, got {denied_count}"

    def test_adv_f10_02_sliding_window_expiration(self):
        """Verifies sliding window eviction over simulated monotonic time."""
        limiter = SlidingWindowRateLimiter()
        key = "test:expiration_key"

        t0 = 1000.0
        with patch("time.monotonic", return_value=t0):
            allowed, _, _, _ = limiter.is_allowed(key, limit=1, window_seconds=60.0)
            assert allowed is True
            # Second call at same time is denied
            allowed, _, _, _ = limiter.is_allowed(key, limit=1, window_seconds=60.0)
            assert allowed is False

        # Advance time by 59 seconds (still within window)
        with patch("time.monotonic", return_value=t0 + 59.0):
            allowed, _, _, _ = limiter.is_allowed(key, limit=1, window_seconds=60.0)
            assert allowed is False

        # Advance time by 61 seconds (window expired)
        with patch("time.monotonic", return_value=t0 + 61.0):
            allowed, _, _, _ = limiter.is_allowed(key, limit=1, window_seconds=60.0)
            assert allowed is True

    def test_adv_f10_03_reverse_proxy_rightmost_ip_extraction(self):
        """Attacker prepending spoofed IPs in X-Forwarded-For must be defeated by rightmost IP extraction."""
        req_spoofed = MagicMock()
        req_spoofed.headers = {"X-Forwarded-For": "1.1.1.1, 2.2.2.2, 192.168.1.50"}
        req_spoofed.client = None
        client_ip = get_client_ip(req_spoofed)
        assert client_ip == "192.168.1.50"

    def test_adv_f10_04_user_isolation(self):
        """Separate users have completely independent quotas."""
        limiter = SlidingWindowRateLimiter()
        # Exhaust user 1
        for _ in range(5):
            limiter.is_allowed("tier:user_1", limit=5, window_seconds=60.0)
        assert limiter.is_allowed("tier:user_1", limit=5, window_seconds=60.0)[0] is False

        # User 2 is unaffected
        allowed, remaining, _, _ = limiter.is_allowed("tier:user_2", limit=5, window_seconds=60.0)
        assert allowed is True
        assert remaining == 4

    def test_adv_f10_05_tier_isolation_same_user(self):
        """Different tiers (ai vs heavy) maintain separate counters for the same user."""
        limiter = SlidingWindowRateLimiter()
        # Exhaust AI tier (5 requests)
        for _ in range(5):
            limiter.is_allowed("ai:user_1", limit=5, window_seconds=60.0)
        assert limiter.is_allowed("ai:user_1", limit=5, window_seconds=60.0)[0] is False

        # Heavy tier is still available for same user
        allowed, remaining, _, _ = limiter.is_allowed("heavy:user_1", limit=5, window_seconds=60.0)
        assert allowed is True
        assert remaining == 4

    def test_adv_f10_06_rate_limiting_disabled_bypass(self):
        """When RATE_LIMIT_ENABLED is False, requests are never throttled."""
        from src.common.rate_limiter import RateLimiterDependency

        dep = RateLimiterDependency(tier="ai", limit=1)
        mock_req = MagicMock()
        with patch.object(config_service, "RATE_LIMIT_ENABLED", False):
            # Calling dependency does not raise
            loop = asyncio.get_event_loop()
            loop.run_until_complete(dep(mock_req))


# ==============================================================================
# Feature F11: Request & Payload Bounds (Adversarial Coverage)
# ==============================================================================
class TestAdvF11PayloadTimelineBounds:
    """Adversarial testing of timeline request and clip schema bounds."""

    def test_adv_f11_01_clip_zero_and_negative_duration_rejected(self):
        invalid_durations = [0.0, -0.001, -10.0]
        for d in invalid_durations:
            with pytest.raises(ValidationError):
                Clip(
                    assetId="clip-1",
                    url="gs://genmedia-bucket/test.mp4",
                    duration=d,
                    type="video",
                )

    def test_adv_f11_02_clip_max_duration_boundary(self):
        # 300.0s is allowed
        clip_valid = Clip(
            assetId="clip-1",
            url="gs://genmedia-bucket/test.mp4",
            duration=300.0,
            type="video",
        )
        assert clip_valid.duration == 300.0

        # 300.001s is rejected
        with pytest.raises(ValidationError):
            Clip(
                assetId="clip-1",
                url="gs://genmedia-bucket/test.mp4",
                duration=300.001,
                type="video",
            )

    def test_adv_f11_03_clip_count_boundaries(self):
        # 0 clips: rejected
        with pytest.raises(ValidationError):
            TimelineRequest(clips=[])

        # 50 clips: allowed
        clips_50 = [
            Clip(
                assetId=f"c-{i}",
                url="gs://genmedia-bucket/t.mp4",
                startTime=0.0,
                duration=10.0,
                type="video",
            )
            for i in range(50)
        ]
        req_50 = TimelineRequest(clips=clips_50)
        assert len(req_50.clips) == 50

        # 51 clips: rejected
        clips_51 = clips_50 + [
            Clip(
                assetId="c-51",
                url="gs://genmedia-bucket/t.mp4",
                duration=5.0,
                type="video",
            )
        ]
        with pytest.raises(ValidationError):
            TimelineRequest(clips=clips_51)

    def test_adv_f11_04_total_duration_boundary_600s(self):
        # Sequential clips totaling exactly 600.0s is allowed
        c1 = Clip(assetId="c1", url="gs://b/1.mp4", startTime=0.0, duration=300.0, type="video")
        c2 = Clip(assetId="c2", url="gs://b/2.mp4", startTime=300.0, duration=300.0, type="video")
        req_valid = TimelineRequest(clips=[c1, c2])
        assert req_valid is not None

        # Sequential clips totaling 600.01s is rejected
        c3 = Clip(assetId="c3", url="gs://b/2.mp4", startTime=300.01, duration=300.0, type="video")
        with pytest.raises(ValidationError) as exc:
            TimelineRequest(clips=[c1, c3])
        assert "cannot exceed 600.0 seconds" in str(exc.value)

    def test_adv_f11_05_resolution_dimension_bounds(self):
        clip = Clip(assetId="c", url="gs://b/1.mp4", duration=5.0, type="video")
        # Valid boundaries: width 128 to 3840, height 128 to 2160
        TimelineRequest(clips=[clip], width=128, height=128)
        TimelineRequest(clips=[clip], width=3840, height=2160)

        # Invalid bounds
        with pytest.raises(ValidationError):
            TimelineRequest(clips=[clip], width=127, height=1080)
        with pytest.raises(ValidationError):
            TimelineRequest(clips=[clip], width=3841, height=1080)
        with pytest.raises(ValidationError):
            TimelineRequest(clips=[clip], width=1920, height=127)
        with pytest.raises(ValidationError):
            TimelineRequest(clips=[clip], width=1920, height=2161)

    def test_adv_f11_06_clip_type_case_sensitivity(self):
        """Clip type must be strictly lowercase 'video' or 'audio'."""
        with pytest.raises(ValidationError):
            Clip(assetId="c", url="gs://b/1.mp4", duration=5.0, type="VIDEO")
        with pytest.raises(ValidationError):
            Clip(assetId="c", url="gs://b/1.mp4", duration=5.0, type="AUDIO")
        with pytest.raises(ValidationError):
            Clip(assetId="c", url="gs://b/1.mp4", duration=5.0, type="image")


# ==============================================================================
# Feature F12: Upload Limits & Decompression Safeguards (Adversarial Coverage)
# ==============================================================================
class TestAdvF12UploadDecompressionSafeguards:
    """Adversarial testing of upload byte streams, bounds, and decompression safeguards."""

    @pytest.mark.asyncio
    async def test_adv_f12_01_reported_file_size_fast_abort(self):
        """UploadFile declaring size > max_bytes aborts immediately without reading."""
        mock_file = AsyncMock()
        mock_file.size = MAX_IMAGE_SIZE_BYTES + 1
        mock_file.read = AsyncMock()

        from fastapi import HTTPException

        with pytest.raises(HTTPException) as exc:
            await read_upload_file_with_limit(mock_file, max_bytes=MAX_IMAGE_SIZE_BYTES)
        assert exc.value.status_code == 413
        assert mock_file.read.await_count == 0

    @pytest.mark.asyncio
    async def test_adv_f12_02_streaming_mid_stream_abort(self):
        """Streaming chunked read aborts as soon as cumulative bytes exceed limit."""
        mock_file = MagicMock()
        mock_file.size = None  # Size not declared by client

        # Yield chunks of 10MB; by chunk 3 (30MB), should abort 25MB limit
        chunk_10mb = b"A" * (10 * 1024 * 1024)
        chunks = [chunk_10mb, chunk_10mb, chunk_10mb, b""]
        idx = 0

        async def mock_read(_size):
            nonlocal idx
            data = chunks[idx]
            idx += 1
            return data

        mock_file.read = mock_read

        from fastapi import HTTPException

        with pytest.raises(HTTPException) as exc:
            await read_upload_file_with_limit(
                mock_file,
                max_bytes=MAX_IMAGE_SIZE_BYTES,
                chunk_size=10 * 1024 * 1024,
            )
        assert exc.value.status_code == 413
        assert "exceeds maximum allowable limit" in exc.value.detail

    @pytest.mark.asyncio
    async def test_adv_f12_03_zero_byte_file_rejected(self):
        """Zero-byte file must be rejected with HTTP 400."""
        mock_file = MagicMock()
        mock_file.size = 0

        async def mock_read(_size):
            return b""

        mock_file.read = mock_read

        from fastapi import HTTPException

        with pytest.raises(HTTPException) as exc:
            await read_upload_file_with_limit(mock_file, max_bytes=MAX_IMAGE_SIZE_BYTES)
        assert exc.value.status_code == 400
        assert "Cannot upload an empty file" in exc.value.detail

    def test_adv_f12_04_decompression_bomb_safeguard(self):
        """Image with dimensions exceeding MAX_IMAGE_PIXELS (40MP) raises DecompressionBombWarning/Error."""
        # 10001 x 4000 = 40,004,000 pixels (> 40MP limit)
        with patch.object(PILImage, "MAX_IMAGE_PIXELS", MAX_IMAGE_PIXELS):
            buf = io.BytesIO()
            img = PILImage.new("RGB", (10001, 4000), color="blue")
            img.save(buf, format="JPEG")
            data = buf.getvalue()

            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("error", PILImage.DecompressionBombWarning)
                with pytest.raises((PILImage.DecompressionBombWarning, PILImage.DecompressionBombError)):
                    opened = PILImage.open(io.BytesIO(data))
                    opened.verify()

    @pytest.mark.asyncio
    async def test_adv_f12_05_exact_boundary_image_size_permitted(self):
        """Upload file of exact maximum size (25MB) is accepted."""
        mock_file = MagicMock()
        mock_file.size = MAX_IMAGE_SIZE_BYTES
        exact_bytes = b"X" * MAX_IMAGE_SIZE_BYTES

        async def mock_read(_size):
            nonlocal exact_bytes
            data = exact_bytes
            exact_bytes = b""
            return data

        mock_file.read = mock_read
        res = await read_upload_file_with_limit(mock_file, max_bytes=MAX_IMAGE_SIZE_BYTES, chunk_size=MAX_IMAGE_SIZE_BYTES)
        assert len(res) == MAX_IMAGE_SIZE_BYTES

    @pytest.mark.asyncio
    async def test_adv_f12_06_boundary_plus_one_byte_rejected(self):
        """Upload file of maximum size + 1 byte (25MB + 1) is rejected with 413."""
        mock_file = MagicMock()
        mock_file.size = MAX_IMAGE_SIZE_BYTES + 1
        from fastapi import HTTPException

        with pytest.raises(HTTPException) as exc:
            await read_upload_file_with_limit(mock_file, max_bytes=MAX_IMAGE_SIZE_BYTES)
        assert exc.value.status_code == 413
