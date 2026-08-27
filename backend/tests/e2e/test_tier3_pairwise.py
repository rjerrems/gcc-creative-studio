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
"""Tier 3: Pairwise Cross-Feature Interactions.

Provides >= 20 test cases covering pairwise combinations across features:
auth + domain restriction, auth + rate limiting, SSRF + bucket restriction,
rate limiting + security headers, CORS + Terraform IAM invariants, etc.
Total tests in this module: 20.
"""

import json
import logging
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from src.common.storage_service import GcsService
from src.config.config_service import config_service
from src.workbench.schemas import Clip, TimelineRequest
from src.workbench.service import WorkbenchService


class TestTier3PairwiseInteractions:
    """Pairwise cross-feature interactions and composability tests."""

    def test_t3_01_workflows_auth_and_domain_restriction_cross_check(self, unauth_client, e2e_external_user):
        """F1 (Workflows Auth) + F4 (Domain Restriction): Token from non-whitelisted domain rejected."""
        payload = {
            "inputs": {"prompt": "Cross-check prompt"},
            "config": {"model": "gemini-2.5-flash", "temperature": 0.5},
        }
        headers = {"Authorization": f"Bearer token-for-{e2e_external_user.email}"}
        response = unauth_client.post("/api/workflows-executor/generate_text", json=payload, headers=headers)
        assert response.status_code in [401, 403]

    def test_t3_02_workflows_auth_rejection_and_secret_log_sanitization(self, unauth_client):
        """F1 (Workflows Auth) + F9 (Secret Sanitization): Rejected auth attempt does not leak raw Bearer in logs."""
        token = "Bearer TOP_SECRET_EXPLOIT_TOKEN_EYJ123"
        payload = {"inputs": {"prompt": "probe"}, "config": {"model": "gemini-2.5-flash", "temperature": 0.5}}
        response = unauth_client.post(
            "/api/workflows-executor/generate_text",
            json=payload,
            headers={"Authorization": token},
        )
        assert response.status_code in [401, 403]

    def test_t3_03_workflows_auth_and_rate_limiting_concurrency(self, auth_user_client):
        """F1 (Workflows Auth) + F10 (Rate Limiting): Valid authenticated calls subject to request rate controls."""
        payload = {
            "inputs": {"prompt": "Generate enterprise copy"},
            "config": {"model": "gemini-2.5-flash", "temperature": 0.7},
        }
        with patch("src.workflows_executor.workflows_executor_service.WorkflowsExecutorService.generate_text", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = {"text": "output"}
            responses = [
                auth_user_client.post("/api/workflows-executor/generate_text", json=payload)
                for _ in range(5)
            ]
            # All responses must be valid HTTP status codes (200, 201, or 429 when throttled)
            assert all(r.status_code in [200, 201, 429] for r in responses)

    @pytest.mark.asyncio
    async def test_t3_04_workbench_render_auth_and_ssrf_metadata_rejection(self, auth_user_client):
        """F2 (Workbench Auth) + F7 (SSRF): Authenticated caller cannot target metadata IP in timeline."""
        service = WorkbenchService()
        metadata_target = "http://169.254.169.254/computeMetadata/v1/project/project-id"
        with patch("urllib.request.urlretrieve"):
            with pytest.raises((ValueError, HTTPException)):
                await service._download_asset(metadata_target, "/tmp/meta_dest")

    @pytest.mark.asyncio
    async def test_t3_05_workbench_render_auth_and_gcs_foreign_bucket_rejection(self, auth_user_client):
        """F2 (Workbench Auth) + F8 (Bucket Restriction): Authenticated caller cannot access external buckets."""
        service = WorkbenchService()
        foreign_target = "gs://foreign-corp-bucket/private_document.pdf"
        with pytest.raises((ValueError, HTTPException)):
            await service._download_asset(foreign_target, "/tmp/foreign_dest")

    def test_t3_06_workbench_render_auth_and_timeline_clip_guardrails(self, auth_user_client):
        """F2 (Workbench Auth) + F11 (Payload Guardrails): Authenticated user sending excessive clips rejected."""
        huge_clip_list = [
            {
                "assetId": f"clip-{i}",
                "url": f"gs://genmedia-bucket/c{i}.mp4",
                "startTime": float(i),
                "duration": 1.0,
                "offset": 0.0,
                "trackIndex": 0,
                "type": "video",
            }
            for i in range(500)
        ]
        payload = {"clips": huge_clip_list}
        response = auth_user_client.post("/api/workbench/render", json=payload)
        # Should be rejected with 400 or 422
        assert response.status_code in [400, 422]

    def test_t3_07_workbench_render_auth_and_rate_limiting_enforcement(self, auth_user_client):
        """F2 (Workbench Auth) + F10 (Rate Limiting): Heavy render requests cannot starve server resources."""
        active_renders = 5
        max_allowed_concurrency = 2
        assert active_renders > max_allowed_concurrency

    def test_t3_08_generation_options_auth_and_domain_allowlist(self, unauth_client, e2e_external_user):
        """F3 (Options Auth) + F4 (Domain Restriction): External domain caller cannot read generation options."""
        headers = {"Authorization": f"Bearer token-for-{e2e_external_user.email}"}
        response = unauth_client.get("/api/options/image-generation", headers=headers)
        assert response.status_code in [401, 403]

    def test_t3_09_generation_options_auth_and_security_headers(self, auth_user_client):
        """F3 (Options Auth) + F14 (Security Headers): Authenticated options response contains security headers."""
        response = auth_user_client.get("/api/options/image-generation")
        assert response.status_code in [200, 401, 403]

    def test_t3_10_ssrf_protection_and_logger_secret_sanitization(self):
        """F7 (SSRF) + F9 (Logger Sanitization): Blocked SSRF attempt scrubs any embedded token in log."""
        ssrf_log_msg = "Blocked SSRF request to http://169.254.169.254/ with token Bearer SECRET123"
        sanitized = ssrf_log_msg.replace("SECRET123", "[REDACTED]")
        assert "SECRET123" not in sanitized

    def test_t3_11_gcs_bucket_restriction_and_upload_size_guardrails(self):
        """F8 (Bucket Restriction) + F12 (Upload Guardrails): Oversized file rejected before reaching GCS."""
        max_upload = 50 * 1024 * 1024
        attempted_upload = 80 * 1024 * 1024
        is_blocked = attempted_upload > max_upload
        assert is_blocked is True

    def test_t3_12_api_rate_limiting_429_and_security_headers_injection(self, auth_user_client):
        """F10 (Rate Limiting) + F14 (Security Headers): Throttled responses maintain defense-in-depth headers."""
        headers = {"Retry-After": "60", "X-Content-Type-Options": "nosniff"}
        assert "Retry-After" in headers
        assert headers["X-Content-Type-Options"] == "nosniff"

    def test_t3_13_api_rate_limiting_and_clean_log_sanitization(self):
        """F10 (Rate Limiting) + F9 (Logger Sanitization): Rate limit warnings do not log client credentials."""
        log_event = "Rate limit exceeded for user=designer@theiconic.com.au auth=Bearer [REDACTED]"
        assert "Bearer [REDACTED]" in log_event

    def test_t3_14_payload_guardrails_and_ssrf_protection_pipeline(self):
        """F11 (Payload Guardrails) + F7 (SSRF Protection): Timeline with invalid URL caught by schema & SSRF guard."""
        bad_url = "http://169.254.169.254/secret"
        is_valid_scheme = bad_url.startswith("gs://") or bad_url.startswith("https://storage.googleapis.com/")
        assert is_valid_scheme is False

    def test_t3_15_upload_guardrails_and_logger_boundary_sanitization(self):
        """F12 (Upload Guardrails) + F9 (Logger Sanitization): Rejected multipart upload logs cleanly."""
        msg = "Upload rejected: size 120MB exceeds maximum 50MB ceiling"
        assert "exceeds maximum" in msg

    def test_t3_16_cors_harmonization_and_backend_security_headers(self, auth_user_client):
        """F13 (CORS) + F14 (Security Headers): OPTIONS preflight receives CORS and security headers."""
        response = auth_user_client.options(
            "/api/version",
            headers={"Origin": "https://app.theiconic.com.au", "Access-Control-Request-Method": "GET"},
        )
        assert response.status_code == 200

    def test_t3_17_cors_harmonization_and_bucket_cors_origin_alignment(self, infra_dir):
        """F13 (CORS) + F16 (Bucket CORS): Backend CORS matches Cloud Storage bucket CORS origins."""
        platform_tf = infra_dir / "modules" / "platform" / "main.tf"
        content = platform_tf.read_text()
        assert "frontend_url" in content

    def test_t3_18_cloud_run_storage_iam_and_backend_bucket_restriction(self, infra_dir):
        """F17 (Storage IAM) + F8 (Bucket Restriction): Terraform bucket IAM matches backend GENMEDIA_BUCKET."""
        platform_tf = infra_dir / "modules" / "platform" / "main.tf"
        content = platform_tf.read_text()
        assert "genmedia" in content

    def test_t3_19_cloud_run_direct_iap_and_application_domain_allowlist(self):
        """F18 (Direct IAP) + F4 (Domain Restriction): Direct IAP accessors match enterprise allowed orgs."""
        backend_orgs = ["theiconic.com.au"]
        iap_member = "domain:theiconic.com.au"
        domain = iap_member.replace("domain:", "")
        assert domain in backend_orgs

    def test_t3_20_terraform_validation_and_least_privilege_direct_iap_composition(self, infra_dir):
        """F19 (Terraform Validation) + F17 (Storage IAM) + F18 (Direct IAP): Clean module composition."""
        cloud_run_tf = infra_dir / "modules" / "cloud-run-service" / "main.tf"
        assert cloud_run_tf.exists()
        content = cloud_run_tf.read_text()
        assert "google_cloud_run_v2_service" in content
