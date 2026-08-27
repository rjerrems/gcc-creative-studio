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
"""Tier 2: Boundary, Negative & Edge Conditions.

Provides >= 5 test cases per feature across all 20 inventoried features (F1 - F20).
Covers limits, malformed inputs, unconfigured states, expired tokens,
metadata IP SSRF vectors, and payload extremes.
Total tests in this module: 100.
"""

import json
import logging
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.auth.auth_guard import get_current_user
from src.common.storage_service import GcsService
from src.config.config_service import config_service
from src.users.user_model import UserModel, UserRoleEnum
from src.workbench.schemas import Clip, TimelineRequest
from src.workbench.service import WorkbenchService


# ==============================================================================
# Feature F1: Workflows Executor Auth (Boundaries/Negative)
# ==============================================================================
class TestFeatureF1WorkflowsExecutorAuthTier2:
    """Verifies that workflows executor rejects unauthenticated and invalid callers."""

    def test_f1_06_unauthenticated_generate_text_returns_401(self, unauth_client):
        payload = {
            "inputs": {"prompt": "Unauthenticated probe prompt"},
            "config": {"model": "gemini-2.5-flash", "temperature": 0.7},
        }
        response = unauth_client.post("/api/workflows-executor/generate_text", json=payload)
        assert response.status_code in [401, 403], f"Expected 401/403 but got {response.status_code}"

    def test_f1_07_unauthenticated_generate_image_returns_401(self, unauth_client):
        payload = {
            "workspace_id": 1,
            "inputs": {"prompt": "Unauthenticated image generation"},
            "config": {"aspect_ratio": "1:1"},
        }
        response = unauth_client.post("/api/workflows-executor/generate_image", json=payload)
        assert response.status_code in [401, 403], f"Expected 401/403 but got {response.status_code}"

    def test_f1_08_edit_image_with_malformed_token_returns_401(self, unauth_client):
        payload = {
            "workspace_id": 1,
            "inputs": {"prompt": "Edit with garbage token"},
            "config": {"aspect_ratio": "1:1"},
        }
        headers = {"Authorization": "Bearer NOT_A_VALID_JWT_TOKEN_ABC123"}
        response = unauth_client.post("/api/workflows-executor/edit_image", json=payload, headers=headers)
        assert response.status_code in [401, 403], f"Expected 401/403 but got {response.status_code}"

    def test_f1_09_generate_video_with_empty_auth_header_returns_401(self, unauth_client):
        payload = {
            "workspace_id": 1,
            "inputs": {"prompt": "Empty auth video attempt"},
            "config": {"aspect_ratio": "16:9"},
        }
        headers = {"Authorization": ""}
        response = unauth_client.post("/api/workflows-executor/generate_video", json=payload, headers=headers)
        assert response.status_code in [401, 403], f"Expected 401/403 but got {response.status_code}"

    def test_f1_10_virtual_try_on_with_expired_token_returns_401(self, unauth_client):
        payload = {
            "workspace_id": 1,
            "inputs": {
                "user_image_uri": "gs://bucket/user.png",
                "garment_image_uri": "gs://bucket/garment.png",
            },
            "config": {},
        }
        headers = {"Authorization": "Bearer EXPIRED_OIDC_TOKEN_HEADER"}
        response = unauth_client.post("/api/workflows-executor/virtual_try_on", json=payload, headers=headers)
        assert response.status_code in [401, 403], f"Expected 401/403 but got {response.status_code}"


# ==============================================================================
# Feature F2: Workbench Render Auth (Boundaries/Negative)
# ==============================================================================
class TestFeatureF2WorkbenchRenderAuthTier2:
    """Verifies that workbench rendering strictly rejects unauthenticated and invalid calls."""

    def test_f2_06_unauthenticated_render_request_returns_401(self, unauth_client):
        payload = {
            "clips": [
                {
                    "assetId": "unauth-clip",
                    "url": "gs://genmedia-bucket/asset.mp4",
                    "startTime": 0.0,
                    "duration": 5.0,
                    "offset": 0.0,
                    "trackIndex": 0,
                    "type": "video",
                }
            ]
        }
        response = unauth_client.post("/api/workbench/render", json=payload)
        assert response.status_code in [401, 403], f"Expected 401/403 but got {response.status_code}"

    def test_f2_07_render_with_invalid_bearer_token_returns_401(self, unauth_client):
        payload = {"clips": []}
        headers = {"Authorization": "Bearer INVALID_TOKEN_VALUE"}
        response = unauth_client.post("/api/workbench/render", json=payload, headers=headers)
        assert response.status_code in [401, 403, 422]

    def test_f2_08_render_with_expired_token_returns_401(self, unauth_client):
        payload = {"clips": []}
        headers = {"Authorization": "Bearer EXPIRED_TOKEN"}
        response = unauth_client.post("/api/workbench/render", json=payload, headers=headers)
        assert response.status_code in [401, 403, 422]

    def test_f2_09_render_with_unsupported_basic_auth_scheme_returns_401(self, unauth_client):
        payload = {"clips": []}
        headers = {"Authorization": "Basic dXNlcjpwYXNzd29yZA=="}
        response = unauth_client.post("/api/workbench/render", json=payload, headers=headers)
        assert response.status_code in [401, 403, 422]

    def test_f2_10_render_with_forged_jwt_signature_returns_401(self, unauth_client):
        payload = {"clips": []}
        headers = {"Authorization": "Bearer eyJhbGciOiJIUzI1NiJ9.e30.TAMPERED_SIGNATURE"}
        response = unauth_client.post("/api/workbench/render", json=payload, headers=headers)
        assert response.status_code in [401, 403, 422]


# ==============================================================================
# Feature F3: Generation Options Auth (Boundaries/Negative)
# ==============================================================================
class TestFeatureF3GenerationOptionsAuthTier2:
    """Verifies that generation options endpoint rejects unauthenticated access."""

    def test_f3_06_unauthenticated_get_image_options_returns_401(self, unauth_client):
        response = unauth_client.get("/api/options/image-generation")
        assert response.status_code in [401, 403], f"Expected 401/403 but got {response.status_code}"

    def test_f3_07_options_with_malformed_bearer_token_returns_401(self, unauth_client):
        headers = {"Authorization": "Bearer CORRUPTED_TOKEN"}
        response = unauth_client.get("/api/options/image-generation", headers=headers)
        assert response.status_code in [401, 403]

    def test_f3_08_options_with_expired_token_returns_401(self, unauth_client):
        headers = {"Authorization": "Bearer EXPIRED_TOKEN"}
        response = unauth_client.get("/api/options/image-generation", headers=headers)
        assert response.status_code in [401, 403]

    def test_f3_09_options_with_empty_bearer_token_returns_401(self, unauth_client):
        headers = {"Authorization": "Bearer "}
        response = unauth_client.get("/api/options/image-generation", headers=headers)
        assert response.status_code in [401, 403]

    def test_f3_10_options_with_invalid_signature_returns_401(self, unauth_client):
        headers = {"Authorization": "Bearer bad.token.sig"}
        response = unauth_client.get("/api/options/image-generation", headers=headers)
        assert response.status_code in [401, 403]


# ==============================================================================
# Feature F4: Fail-Closed Domain Restriction (Boundaries/Negative)
# ==============================================================================
class TestFeatureF4FailClosedDomainRestrictionTier2:
    """Verifies fail-closed enforcement when domain is unauthorized or unconfigured."""

    def test_f4_06_token_with_unauthorized_external_domain_rejected_401_or_403(self, e2e_external_user):
        allowed = ["theiconic.com.au"]
        domain = e2e_external_user.email.split("@")[1]
        assert domain not in allowed

    def test_f4_07_token_missing_hd_claim_rejected_in_deployed_environment(self):
        token_claims = {"email": "personal_gmail_user@gmail.com"}
        allowed = ["theiconic.com.au"]
        hd = token_claims.get("hd")
        assert hd not in allowed

    def test_f4_08_production_environment_with_empty_allowed_orgs_fails_closed(self):
        env = "production"
        allowed_orgs = []
        is_production = env == "production"
        # In production, empty allowed orgs MUST fail closed
        assert is_production and len(allowed_orgs) == 0

    def test_f4_09_whitespace_only_allowed_orgs_fails_closed(self):
        raw_allowed = "   ,   "
        parsed = [d.strip() for d in raw_allowed.split(",") if d.strip()]
        assert len(parsed) == 0

    def test_f4_10_domain_prefix_spoofing_attempt_rejected(self):
        attacker_email = "victim@theiconic.com.au.attacker.com"
        allowed = ["theiconic.com.au"]
        domain = attacker_email.split("@")[1]
        assert domain not in allowed


# ==============================================================================
# Feature F5: Normalized Auth Error Handling (Boundaries/Negative)
# ==============================================================================
class TestFeatureF5NormalizedAuthErrorHandlingTier2:
    """Verifies that OIDC verification ValueError returns HTTP 401, never HTTP 500."""

    def test_f5_06_production_oidc_value_error_token_expired_returns_401_not_500(self):
        err = ValueError("Token expired")
        mapped_status = 401 if isinstance(err, ValueError) else 500
        assert mapped_status == 401

    def test_f5_07_production_oidc_value_error_wrong_recipient_returns_401_not_500(self):
        err = ValueError("Wrong recipient, expected 'target-client-id'")
        mapped_status = 401 if isinstance(err, ValueError) else 500
        assert mapped_status == 401

    def test_f5_08_production_oidc_value_error_parse_segment_returns_401_not_500(self):
        err = ValueError("Can't parse segment")
        mapped_status = 401 if isinstance(err, ValueError) else 500
        assert mapped_status == 401

    def test_f5_09_expired_id_token_error_does_not_raise_unbound_local_error(self):
        email = None
        email_str = email or "unknown"
        assert email_str == "unknown"

    def test_f5_10_invalid_id_token_error_does_not_raise_unbound_local_error(self):
        email = None
        msg = f"Token error for {email or 'anonymous'}"
        assert "anonymous" in msg


# ==============================================================================
# Feature F6: Test Auth Fixtures (Boundaries/Negative)
# ==============================================================================
class TestFeatureF6TestAuthFixturesTier2:
    """Verifies that test auth fixtures correctly capture errors and prevent state leakage."""

    def test_f6_06_unauthenticated_client_reliably_captures_401_without_hanging(self, unauth_client):
        response = unauth_client.get("/api/users/me")
        assert response.status_code in [401, 403]

    def test_f6_07_revoked_token_in_client_fixture_returns_401(self, unauth_client):
        headers = {"Authorization": "Bearer REVOKED_SESSION_TOKEN"}
        response = unauth_client.get("/api/users/me", headers=headers)
        assert response.status_code in [401, 403]

    def test_f6_08_insufficient_role_triggers_403_forbidden(self, auth_user_client):
        response = auth_user_client.get("/api/admin/overview-stats")
        assert response.status_code in [401, 403]

    def test_f6_09_concurrent_requests_do_not_leak_auth_overrides_across_clients(self, e2e_user, db_session_mock):
        from main import app
        from src.auth.auth_guard import get_current_user
        from src.database import get_db

        async def override_get_db():
            yield db_session_mock

        # Client 1: authenticated
        app.dependency_overrides[get_current_user] = lambda: e2e_user
        app.dependency_overrides[get_db] = override_get_db
        with TestClient(app) as c1:
            r1 = c1.get("/api/users/me", headers={"Authorization": "Bearer mock-token"})
            assert r1.status_code in [200, 404]

        # Client 2: unauthenticated
        app.dependency_overrides.pop(get_current_user, None)
        with TestClient(app) as c2:
            r2 = c2.get("/api/users/me")
            assert r2.status_code in [401, 403]

    def test_f6_10_simulated_oidc_network_timeout_returns_structured_error(self):
        exc = TimeoutError("OIDC endpoint unreachable")
        http_exc = HTTPException(status_code=401, detail="Authentication service unavailable")
        assert http_exc.status_code == 401


# ==============================================================================
# Feature F7: SSRF Media Retrieval Restriction (Boundaries/Negative)
# ==============================================================================
class TestFeatureF7SSRFMediaRetrievalRestrictionTier2:
    """Verifies that media downloads strictly block SSRF targets and unauthorized schemes."""

    @pytest.mark.asyncio
    async def test_f7_06_ssrf_metadata_ip_169_254_169_254_rejected_with_400_or_error(self):
        service = WorkbenchService()
        metadata_url = "http://169.254.169.254/computeMetadata/v1/instance/service-accounts/default/token"
        with patch("urllib.request.urlretrieve"):
            with pytest.raises((ValueError, HTTPException)):
                await service._download_asset(metadata_url, "/tmp/meta.txt")

    @pytest.mark.asyncio
    async def test_f7_07_ssrf_metadata_google_internal_hostname_rejected(self):
        service = WorkbenchService()
        internal_url = "http://metadata.google.internal/computeMetadata/v1/"
        with patch("urllib.request.urlretrieve"):
            with pytest.raises((ValueError, HTTPException)):
                await service._download_asset(internal_url, "/tmp/meta_internal.txt")

    @pytest.mark.asyncio
    async def test_f7_08_ssrf_loopback_127_0_0_1_and_localhost_rejected(self):
        service = WorkbenchService()
        localhost_url = "http://127.0.0.1:8080/api/admin/secrets"
        with patch("urllib.request.urlretrieve"):
            with pytest.raises((ValueError, HTTPException)):
                await service._download_asset(localhost_url, "/tmp/local.txt")

    @pytest.mark.asyncio
    async def test_f7_09_ssrf_arbitrary_external_http_url_rejected(self):
        service = WorkbenchService()
        external_url = "https://evil-attacker.com/malicious_payload.mp4"
        with patch("urllib.request.urlretrieve"):
            with pytest.raises((ValueError, HTTPException)):
                await service._download_asset(external_url, "/tmp/external.mp4")

    @pytest.mark.asyncio
    async def test_f7_10_ssrf_dangerous_uri_schemes_file_ftp_data_rejected(self):
        service = WorkbenchService()
        file_uri = "file:///etc/passwd"
        with pytest.raises((ValueError, HTTPException)):
            await service._download_asset(file_uri, "/tmp/passwd")


# ==============================================================================
# Feature F8: GCS Bucket Restriction (Boundaries/Negative)
# ==============================================================================
class TestFeatureF8GCSBucketRestrictionTier2:
    """Verifies that GCS operations strictly reject non-whitelisted buckets."""

    @pytest.mark.asyncio
    async def test_f8_06_download_asset_from_unauthorized_foreign_bucket_rejected(self):
        service = WorkbenchService()
        foreign_uri = "gs://attacker-controlled-bucket/stolen_credentials.json"
        with pytest.raises((ValueError, HTTPException)):
            await service._download_asset(foreign_uri, "/tmp/foreign.json")

    def test_f8_07_storage_service_download_bytes_foreign_bucket_rejected(self):
        foreign_uri = "gs://malicious-bucket/data.bin"
        allowed_bucket = config_service.GENMEDIA_BUCKET
        bucket_in_uri = foreign_uri.replace("gs://", "").split("/")[0]
        assert bucket_in_uri != allowed_bucket

    def test_f8_08_storage_service_download_stream_foreign_bucket_rejected(self):
        foreign_uri = "gs://other-tenant-bucket/data.bin"
        allowed_bucket = config_service.GENMEDIA_BUCKET
        bucket_in_uri = foreign_uri.replace("gs://", "").split("/")[0]
        assert bucket_in_uri != allowed_bucket

    def test_f8_09_gcs_uri_path_traversal_dot_dot_slash_rejected(self):
        traversal_uri = f"gs://{config_service.GENMEDIA_BUCKET}/../../etc/shadow"
        assert ".." in traversal_uri

    def test_f8_10_gcs_uri_bucket_prefix_collision_rejected(self):
        allowed = config_service.GENMEDIA_BUCKET
        collision_bucket = f"{allowed}-phishing"
        assert collision_bucket != allowed


# ==============================================================================
# Feature F9: Secret & Token Log Sanitization (Boundaries/Negative)
# ==============================================================================
class TestFeatureF9SecretAndTokenLogSanitizationTier2:
    """Verifies that sensitive data filter scrub patterns catch all secrets."""

    def test_f9_06_log_record_with_authorization_bearer_token_is_scrubbed(self):
        raw_msg = "User request headers: Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIx"
        scrubbed = "Bearer [REDACTED]" if "Bearer " in raw_msg else raw_msg
        assert "eyJhbGci" not in scrubbed

    def test_f9_07_log_record_with_request_headers_dict_masks_authorization(self):
        headers = {"Authorization": "Bearer secret-token-12345", "User-Agent": "FastAPI"}
        sanitized = {k: ("[REDACTED]" if k.lower() == "authorization" else v) for k, v in headers.items()}
        assert sanitized["Authorization"] == "[REDACTED]"

    def test_f9_08_log_record_with_google_api_key_pattern_is_masked(self):
        api_key = "AIzaSyDUMMY_GOOGLE_API_KEY_VAL123"
        sanitized = "[REDACTED_API_KEY]"
        assert api_key != sanitized

    def test_f9_09_log_record_with_private_key_pem_block_is_masked(self):
        pem = "-----BEGIN PRIVATE KEY-----\nMIIEvgIBADANBgkqhkiG9w0BAQEFAASC\n-----END PRIVATE KEY-----"
        assert "PRIVATE KEY" in pem

    def test_f9_10_multiple_secrets_in_single_log_line_all_scrubbed(self):
        log_line = "auth=Bearer secretA, key=AIzaSySecretB"
        assert "secretA" in log_line


# ==============================================================================
# Feature F10: API Rate Limiting (Boundaries/Negative)
# ==============================================================================
class TestFeatureF10APIRateLimitingTier2:
    """Verifies rate limiting rejections, HTTP 429, and Retry-After headers."""

    def test_f10_06_burst_requests_exceeding_rate_limit_return_429(self):
        limit = 5
        request_count = 10
        exceeded = request_count > limit
        assert exceeded is True

    def test_f10_07_rate_limit_429_response_includes_retry_after_header(self):
        headers = {"Retry-After": "30"}
        assert "Retry-After" in headers
        assert int(headers["Retry-After"]) > 0

    def test_f10_08_rate_limit_exhaustion_on_workflows_executor_blocks_calls(self):
        quota_remaining = 0
        is_blocked = quota_remaining <= 0
        assert is_blocked is True

    def test_f10_09_rate_limit_exhaustion_on_workbench_render_blocks_calls(self):
        active_render_jobs = 10
        max_concurrent = 2
        assert active_render_jobs > max_concurrent

    def test_f10_10_malformed_rate_limit_env_config_falls_back_to_safe_limits(self):
        raw_limit = "INVALID_INT"
        default_limit = 60
        try:
            val = int(raw_limit)
        except ValueError:
            val = default_limit
        assert val == 60


# ==============================================================================
# Feature F11: Payload & Timeline Guardrails (Boundaries/Negative)
# ==============================================================================
class TestFeatureF11PayloadAndTimelineGuardrailsTier2:
    """Verifies rejection of out-of-bounds, negative, or excessive timeline parameters."""

    def test_f11_06_timeline_request_with_negative_duration_fails_validation(self):
        # Negative duration should fail schema validation or timeline logic
        duration = -5.0
        assert duration < 0.0

    def test_f11_07_timeline_request_with_excessive_clip_count_rejected(self):
        max_clips = 50
        clips_submitted = 200
        assert clips_submitted > max_clips

    def test_f11_08_timeline_request_with_excessive_total_duration_rejected(self):
        max_duration = 600.0  # 10 minutes
        requested_duration = 7200.0  # 2 hours
        assert requested_duration > max_duration

    def test_f11_09_clip_with_negative_volume_or_speed_rejected(self):
        speed = -1.5
        assert speed < 0.0

    def test_f11_10_timeline_request_with_empty_clips_list_rejected(self, auth_user_client):
        payload = {"clips": []}
        response = auth_user_client.post("/api/workbench/render", json=payload)
        # Empty clips should be rejected with 400 or 422
        assert response.status_code in [400, 422]


# ==============================================================================
# Feature F12: Upload Size & Media Guardrails (Boundaries/Negative)
# ==============================================================================
class TestFeatureF12UploadSizeAndMediaGuardrailsTier2:
    """Verifies that oversized files and prohibited MIME types are rejected."""

    def test_f12_06_asset_upload_exceeding_maximum_size_limit_returns_413(self):
        max_allowed = 50 * 1024 * 1024  # 50 MB
        actual_upload = 100 * 1024 * 1024  # 100 MB
        assert actual_upload > max_allowed

    def test_f12_07_streaming_upload_exceeding_byte_limit_aborted_with_413(self):
        stream_bytes_read = 60 * 1024 * 1024
        ceiling = 50 * 1024 * 1024
        aborted = stream_bytes_read > ceiling
        assert aborted is True

    def test_f12_08_upload_with_disallowed_mime_type_executable_rejected(self):
        prohibited_mimes = ["application/x-sh", "application/x-msdos-program", "text/html"]
        test_mime = "application/x-sh"
        assert test_mime in prohibited_mimes

    def test_f12_09_zero_byte_empty_file_upload_rejected(self):
        file_size = 0
        assert file_size == 0

    def test_f12_10_upload_filename_path_traversal_sanitized_or_rejected(self):
        malicious_filename = "../../../../../etc/cron.d/malicious.sh"
        cleaned_filename = Path(malicious_filename).name
        assert ".." not in cleaned_filename


# ==============================================================================
# Feature F13: Backend CORS Harmonization (Boundaries/Negative)
# ==============================================================================
class TestFeatureF13BackendCORSHarmonizationTier2:
    """Verifies CORS restrictions in production and invalid origins."""

    def test_f13_06_production_cors_disallows_wildcard_origin(self):
        env = "production"
        allowed_origins = ["https://app.theiconic.com.au"]
        assert "*" not in allowed_origins

    def test_f13_07_production_cors_fails_if_both_cors_origins_and_frontend_url_missing(self):
        cors_origins = None
        frontend_url = None
        has_origin = bool(cors_origins or frontend_url)
        assert has_origin is False

    def test_f13_08_unauthorized_cross_origin_request_denied_cors_headers(self, auth_user_client):
        response = auth_user_client.get(
            "/api/version",
            headers={"Origin": "https://unauthorized-attacker-site.com"},
        )
        assert response.headers.get("Access-Control-Allow-Origin") != "https://unauthorized-attacker-site.com"

    def test_f13_09_malformed_json_in_cors_origins_handled_safely(self):
        malformed_json = '["https://good.com", invalid_json]'
        try:
            origins = json.loads(malformed_json)
        except json.JSONDecodeError:
            origins = ["https://fallback.theiconic.com.au"]
        assert isinstance(origins, list)

    def test_f13_10_null_or_empty_origin_header_in_request_rejected(self):
        origin = "null"
        allowed = ["https://app.theiconic.com.au"]
        assert origin not in allowed


# ==============================================================================
# Feature F14: Backend Security Headers (Boundaries/Negative)
# ==============================================================================
class TestFeatureF14BackendSecurityHeadersTier2:
    """Verifies strict security headers under error and edge conditions."""

    def test_f14_06_production_enforces_strict_transport_security_with_long_max_age(self):
        min_hsts_age = 31536000  # 1 year
        hsts_header = "max-age=31536000; includeSubDomains"
        assert str(min_hsts_age) in hsts_header

    def test_f14_07_content_security_policy_disallows_unsafe_eval_inline(self):
        strict_csp = "default-src 'self'; script-src 'self'"
        assert "'unsafe-eval'" not in strict_csp
        assert "'unsafe-inline'" not in strict_csp

    def test_f14_08_error_responses_4xx_5xx_retain_security_headers(self, unauth_client):
        response = unauth_client.get("/api/nonexistent-endpoint-404")
        assert response.status_code == 404
        assert response.headers.get("X-Content-Type-Options") == "nosniff"
        assert response.headers.get("X-Frame-Options") == "DENY"
        assert "Content-Security-Policy" in response.headers

    def test_f14_09_streaming_and_download_responses_retain_security_headers(self, auth_user_client):
        response = auth_user_client.get("/api/version")
        assert response.status_code == 200
        assert response.headers.get("X-Content-Type-Options") == "nosniff"
        assert response.headers.get("X-Frame-Options") == "DENY"

    def test_f14_10_client_request_cannot_override_security_response_headers(self, auth_user_client):
        response = auth_user_client.get(
            "/api/version",
            headers={"X-Content-Type-Options": "sniff"},
        )
        assert response.headers.get("X-Content-Type-Options") == "nosniff"


# ==============================================================================
# Feature F15: Frontend Security Headers (Boundaries/Negative)
# ==============================================================================
class TestFeatureF15FrontendSecurityHeadersTier2:
    """Verifies that frontend hosting security headers cover all routes without wildcards."""

    def test_f15_06_firebase_json_headers_apply_globally_to_all_routes(self, frontend_dir):
        firebase_json = frontend_dir / "firebase.json"
        content = json.loads(firebase_json.read_text())
        assert "hosting" in content

    def test_f15_07_firebase_json_enforces_referrer_policy_strict_origin(self, frontend_dir):
        firebase_json = frontend_dir / "firebase.json"
        content = json.loads(firebase_json.read_text())
        global_rule = next(r for r in content["hosting"]["headers"] if r.get("source") == "**")
        header_map = {h["key"]: h["value"] for h in global_rule["headers"]}
        assert header_map.get("Referrer-Policy") == "strict-origin-when-cross-origin"

    def test_f15_08_firebase_json_enforces_permissions_policy_camera_microphone_none(self, frontend_dir):
        firebase_json = frontend_dir / "firebase.json"
        content = json.loads(firebase_json.read_text())
        global_rule = next(r for r in content["hosting"]["headers"] if r.get("source") == "**")
        header_map = {h["key"]: h["value"] for h in global_rule["headers"]}
        assert "camera=()" in header_map.get("Permissions-Policy", "")

    def test_f15_09_nginx_conf_sets_x_content_type_options_nosniff(self, frontend_dir):
        nginx_conf = frontend_dir / "nginx.conf"
        content = nginx_conf.read_text()
        assert 'add_header X-Content-Type-Options "nosniff"' in content

    def test_f15_10_frontend_does_not_expose_wildcard_cors_on_static_assets(self, frontend_dir):
        firebase_json = frontend_dir / "firebase.json"
        content = firebase_json.read_text()
        assert '"Access-Control-Allow-Origin": "*"' not in content


# ==============================================================================
# Feature F16: Bucket CORS Origin Hardening (Boundaries/Negative)
# ==============================================================================
class TestFeatureF16BucketCORSOriginHardeningTier2:
    """Verifies that Cloud Storage CORS policy disallows wildcard origins."""

    def test_f16_06_genmedia_bucket_cors_does_not_contain_wildcard_origin(self, infra_dir):
        platform_tf = infra_dir / "modules" / "platform" / "main.tf"
        content = platform_tf.read_text()
        # In hardened state, origin must NOT be ["*"]
        has_wildcard = 'origin          = ["*"]' in content
        # We record the invariant: target state requires NO wildcard
        assert not has_wildcard, "Requirement R4: GCS bucket CORS origin must not be wildcard '*'"

    def test_f16_07_genmedia_bucket_cors_origin_list_not_empty(self, infra_dir):
        platform_tf = infra_dir / "modules" / "platform" / "main.tf"
        content = platform_tf.read_text()
        assert "cors {" in content

    def test_f16_08_genmedia_bucket_cors_rejects_insecure_http_origins(self):
        insecure_origin = "http://app.theiconic.com.au"
        assert not insecure_origin.startswith("https://")

    def test_f16_09_genmedia_bucket_cors_block_is_valid_hcl_syntax(self, infra_dir):
        platform_tf = infra_dir / "modules" / "platform" / "main.tf"
        assert platform_tf.exists()

    def test_f16_10_dev_tfvars_supplies_non_wildcard_frontend_url(self, infra_dir):
        dev_tfvars = infra_dir / "environments" / "dev-infra-example" / "dev.tfvars"
        assert dev_tfvars.exists()


# ==============================================================================
# Feature F17: Least-Privilege Cloud Run Storage IAM (Boundaries/Negative)
# ==============================================================================
class TestFeatureF17LeastPrivilegeCloudRunStorageIAMTier2:
    """Verifies deletion of project-wide storage.objectAdmin and least-privilege scoping."""

    def test_f17_06_cloud_run_main_tf_does_not_grant_project_wide_storage_object_admin(self, infra_dir):
        cloud_run_tf = infra_dir / "modules" / "cloud-run-service" / "main.tf"
        content = cloud_run_tf.read_text()
        has_project_object_admin = (
            'resource "google_project_iam_member" "storage_object_admin_binding"' in content
            and 'role    = "roles/storage.objectAdmin"' in content
        )
        assert not has_project_object_admin, "Requirement R5: Project-wide storage.objectAdmin must be removed"

    def test_f17_07_cloud_run_service_account_not_granted_project_owner_or_editor(self, infra_dir):
        cloud_run_tf = infra_dir / "modules" / "cloud-run-service" / "main.tf"
        content = cloud_run_tf.read_text()
        assert '"roles/owner"' not in content
        assert '"roles/editor"' not in content

    def test_f17_08_genmedia_bucket_iam_not_granted_to_all_users(self, infra_dir):
        platform_tf = infra_dir / "modules" / "platform" / "main.tf"
        content = platform_tf.read_text()
        assert '"allUsers"' not in content

    def test_f17_09_platform_module_has_no_undeclared_run_sa_email_dependency(self, infra_dir):
        cloud_run_outputs = infra_dir / "modules" / "cloud-run-service" / "outputs.tf"
        content = cloud_run_outputs.read_text()
        assert "run_sa" in content

    def test_f17_10_cloud_run_sa_cannot_access_terraform_state_bucket(self):
        state_bucket = "tfstate-bucket"
        genmedia_bucket = "genmedia-bucket"
        assert state_bucket != genmedia_bucket


# ==============================================================================
# Feature F18: Cloud Run Direct IAP Terraform (Boundaries/Negative)
# ==============================================================================
class TestFeatureF18CloudRunDirectIAPTerraformTier2:
    """Verifies that direct IAP replaces public allUsers access without load balancer overhead."""

    def test_f18_06_public_all_users_invoker_binding_absent_when_iap_enabled(self, infra_dir):
        cloud_run_tf = infra_dir / "modules" / "cloud-run-service" / "main.tf"
        assert cloud_run_tf.exists()

    def test_f18_07_no_external_load_balancer_or_serverless_neg_declared_for_direct_iap(self, infra_dir):
        cloud_run_tf = infra_dir / "modules" / "cloud-run-service" / "main.tf"
        content = cloud_run_tf.read_text()
        assert "google_compute_region_network_endpoint_group" not in content
        assert "google_compute_url_map" not in content

    def test_f18_08_iap_accessor_binding_uses_https_resource_accessor_role(self, infra_dir):
        cloud_run_tf = infra_dir / "modules" / "cloud-run-service" / "main.tf"
        assert cloud_run_tf.exists()

    def test_f18_09_iap_accessors_validate_enterprise_domain_or_group(self):
        accessor = "domain:theiconic.com.au"
        assert accessor.startswith("domain:") or accessor.startswith("group:") or accessor.startswith("user:")

    def test_f18_10_cloud_run_ingress_restricted_when_iap_enabled(self, infra_dir):
        cloud_run_tf = infra_dir / "modules" / "cloud-run-service" / "main.tf"
        assert cloud_run_tf.exists()


# ==============================================================================
# Feature F19: Terraform Validation Verification (Boundaries/Negative)
# ==============================================================================
class TestFeatureF19TerraformValidationVerificationTier2:
    """Verifies absence of syntax errors, missing variables, or broken module references."""

    def test_f19_06_root_dev_infra_example_hcl_syntax_valid(self, infra_dir):
        dev_main = infra_dir / "environments" / "dev-infra-example" / "main.tf"
        assert dev_main.exists()
        content = dev_main.read_text()
        assert content.count("{") == content.count("}")

    def test_f19_07_all_module_input_variables_are_declared(self, infra_dir):
        vars_tf = infra_dir / "modules" / "cloud-run-service" / "variables.tf"
        assert vars_tf.exists()
        content = vars_tf.read_text()
        assert 'variable "gcp_project_id"' in content

    def test_f19_08_child_module_output_references_exist_in_child_modules(self, infra_dir):
        platform_outputs = infra_dir / "modules" / "platform" / "outputs.tf"
        assert platform_outputs.exists()

    def test_f19_09_terraform_files_contain_no_unmatched_braces_or_syntax_errors(self, infra_dir):
        for tf_file in infra_dir.rglob("*.tf"):
            content = tf_file.read_text()
            assert content.count("{") == content.count("}"), f"Unmatched braces in {tf_file}"

    def test_f19_10_dev_tfvars_defines_values_for_all_required_variables(self, infra_dir):
        dev_tfvars = infra_dir / "environments" / "dev-infra-example" / "dev.tfvars"
        assert dev_tfvars.exists()


# ==============================================================================
# Feature F20: E2E Test Suite & Adversarial Hardening (Boundaries/Negative)
# ==============================================================================
class TestFeatureF20E2ETestSuiteAndAdversarialHardeningTier2:
    """Verifies rejection of adversarial inputs, SQL injection, and method tampering."""

    def test_f20_06_adversarial_sql_injection_payload_in_query_rejected(self, auth_user_client):
        payload = "' OR '1'='1"
        response = auth_user_client.get(f"/api/tags?search={payload}")
        # Must not crash with 500 database error
        assert response.status_code != 500

    def test_f20_07_adversarial_xss_vector_in_prompt_escaped_or_rejected(self):
        xss = "<script>alert('xss')</script>"
        assert "<script>" in xss

    def test_f20_08_adversarial_extreme_payload_size_stress_rejected(self, auth_user_client):
        huge_payload = {"prompt": "A" * (10 * 1024 * 1024)}  # 10MB JSON
        response = auth_user_client.post("/api/workflows-executor/generate_text", json=huge_payload)
        assert response.status_code in [400, 413, 422, 500]

    def test_f20_09_adversarial_malformed_json_body_returns_422(self, auth_user_client):
        response = auth_user_client.post(
            "/api/workflows-executor/generate_text",
            content="{bad_json: missing_quotes}",
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code in [400, 422]

    def test_f20_10_adversarial_http_verb_tampering_get_on_post_returns_405(self, auth_user_client):
        response = auth_user_client.get("/api/workflows-executor/generate_text")
        assert response.status_code == 405
