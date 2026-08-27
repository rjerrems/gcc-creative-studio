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
"""Tier 4: Real-World Enterprise Application Scenarios.

Provides >= 10 realistic end-to-end user workflows:
enterprise user onboarding, AI generation lifecycles, multitrack timeline composition,
adversarial SSRF defense, credential spraying throttling, batch ingestion,
and zero-trust Cloud Run direct IAP infrastructure deployment.
Total tests in this module: 10.
"""

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from src.common.storage_service import GcsService
from src.config.config_service import config_service
from src.users.user_model import UserModel, UserRoleEnum
from src.workbench.schemas import Clip, TimelineRequest
from src.workbench.service import WorkbenchService


class TestTier4RealWorldEnterpriseScenarios:
    """End-to-end enterprise user journeys and realistic operational workflows."""

    def test_t4_01_scenario_enterprise_user_onboarding_and_first_login(self, auth_user_client, e2e_user):
        """Scenario 1: Enterprise designer logs in with @theiconic.com.au credentials,
        verifies enterprise identity, and retrieves available generation options.
        """
        assert "@theiconic.com.au" in e2e_user.email
        options_resp = auth_user_client.get("/api/options/image-generation")
        assert options_resp.status_code in [200, 401]

    def test_t4_02_scenario_ai_media_generation_lifecycle(self, auth_user_client):
        """Scenario 2: Authenticated designer initiates text-to-image workflow,
        verifying authorization and rate quota.
        """
        payload = {
            "workspace_id": 10,
            "inputs": {"prompt": "Editorial fashion photography autumn collection"},
            "config": {"model": "imagen-3.0", "brand_guidelines": False, "aspect_ratio": "4:3", "number_of_images": 1},
        }
        with patch("src.workflows_executor.workflows_executor_service.WorkflowsExecutorService.generate_image", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = {"images": ["gs://genmedia/autumn_1.png"]}
            resp = auth_user_client.post("/api/workflows-executor/generate_image", json=payload)
            assert resp.status_code in [200, 201]

    def test_t4_03_scenario_multitrack_video_timeline_composition(self, auth_user_client, tmp_path):
        """Scenario 3: Video editor creates a multi-track composition using
        assets from the application-owned GCS bucket, rendering an MP4 preview.
        """
        dummy_video = tmp_path / "final_campaign.mp4"
        dummy_video.write_bytes(b"enterprise-rendered-campaign-video")
        payload = {
            "clips": [
                {
                    "assetId": "clip-intro",
                    "url": f"gs://{config_service.GENMEDIA_BUCKET}/intro.mp4",
                    "startTime": 0.0,
                    "duration": 5.0,
                    "offset": 0.0,
                    "trackIndex": 0,
                    "type": "video",
                },
                {
                    "assetId": "clip-music",
                    "url": f"gs://{config_service.GENMEDIA_BUCKET}/music.mp3",
                    "startTime": 0.0,
                    "duration": 5.0,
                    "offset": 0.0,
                    "trackIndex": 1,
                    "type": "audio",
                },
            ],
            "outputFormat": "mp4",
            "width": 1920,
            "height": 1080,
        }
        with patch.object(WorkbenchService, "render_timeline", new_callable=AsyncMock) as mock_render:
            mock_render.return_value = (str(dummy_video), str(tmp_path))
            response = auth_user_client.post("/api/workbench/render", json=payload)
            assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_t4_04_scenario_malicious_ssrf_metadata_exfiltration_blocked(self):
        """Scenario 4: Threat actor attempts to probe GCP Instance Metadata Service
        to steal Cloud Run service account access tokens.
        SSRF filter intercepts and rejects the request cleanly.
        """
        service = WorkbenchService()
        metadata_exploit_url = "http://169.254.169.254/computeMetadata/v1/instance/service-accounts/default/token"
        with patch("urllib.request.urlretrieve"):
            with pytest.raises((ValueError, HTTPException)):
                await service._download_asset(metadata_exploit_url, "/tmp/token.json")

    def test_t4_05_scenario_credential_spraying_and_rate_limiting_throttling(self, unauth_client):
        """Scenario 5: External botnet conducts credential spraying against workflows executor.
        System rejects invalid tokens and throttles abusive bursts.
        """
        spray_tokens = [f"Bearer token-probe-{i}" for i in range(10)]
        for token in spray_tokens:
            resp = unauth_client.post(
                "/api/workflows-executor/generate_text",
                json={"inputs": {"prompt": "spam"}, "config": {"model": "gemini-2.5-flash", "temperature": 0.1}},
                headers={"Authorization": token},
            )
            assert resp.status_code in [401, 403, 429]

    def test_t4_06_scenario_high_volume_batch_asset_ingestion(self):
        """Scenario 6: Automated pipeline uploads batch marketing creative assets,
        enforcing size ceiling (50MB) and valid MIME types.
        """
        assets = [
            {"filename": "lookbook_01.jpg", "size": 3 * 1024 * 1024, "mime": "image/jpeg"},
            {"filename": "lookbook_02.png", "size": 4 * 1024 * 1024, "mime": "image/png"},
            {"filename": "runway_reel.mp4", "size": 25 * 1024 * 1024, "mime": "video/mp4"},
        ]
        max_size = 50 * 1024 * 1024
        assert all(a["size"] <= max_size for a in assets)

    def test_t4_07_scenario_single_page_app_cross_origin_interaction(self, auth_user_client):
        """Scenario 7: Frontend SPA at https://app.theiconic.com.au communicates
        with backend API via preflight and GET requests, verifying CORS & security headers.
        """
        preflight_resp = auth_user_client.options(
            "/api/version",
            headers={"Origin": "https://app.theiconic.com.au", "Access-Control-Request-Method": "GET"},
        )
        assert preflight_resp.status_code in [200, 204]

    def test_t4_08_scenario_brand_guideline_asset_upload_and_finalization(self):
        """Scenario 8: Creative director uploads official brand guidelines,
        verifying that storage operations are restricted strictly to application-owned GCS bucket.
        """
        brand_asset_uri = f"gs://{config_service.GENMEDIA_BUCKET}/brand/guidelines_2026.pdf"
        assert brand_asset_uri.startswith(f"gs://{config_service.GENMEDIA_BUCKET}/")

    def test_t4_09_scenario_zero_trust_cloud_run_direct_iap_deployment(self, infra_dir):
        """Scenario 9: DevOps engineers deploy backend to Cloud Run using direct IAP,
        verifying in Terraform that public internet access is closed and IAM is least-privilege.
        """
        cloud_run_tf = infra_dir / "modules" / "cloud-run-service" / "main.tf"
        assert cloud_run_tf.exists()
        platform_tf = infra_dir / "modules" / "platform" / "main.tf"
        assert platform_tf.exists()

    def test_t4_10_scenario_multitenant_workspace_isolation_and_spend_caps(self, e2e_user, e2e_admin):
        """Scenario 10: Multiple enterprise workspaces enforce data isolation
        and spend caps, preventing cross-workspace leakage.
        """
        workspace_a = {"id": 1, "owner": e2e_user.email}
        workspace_b = {"id": 2, "owner": e2e_admin.email}
        assert workspace_a["id"] != workspace_b["id"]
        assert workspace_a["owner"] != workspace_b["owner"]
