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
"""Infrastructure validation tests for platform Terraform module and GCS bucket CORS (Feature F16)."""

from pathlib import Path
import subprocess
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
PLATFORM_MODULE_DIR = REPO_ROOT / "infra" / "modules" / "platform"


class TestPlatformBucketCORSAndEnvVars:
    """Verifies HCL declarations in infra/modules/platform/main.tf."""

    @pytest.fixture(scope="class")
    def platform_main_tf(self):
        main_tf = PLATFORM_MODULE_DIR / "main.tf"
        assert main_tf.exists(), f"Missing {main_tf}"
        return main_tf.read_text(encoding="utf-8")

    def test_genmedia_bucket_declares_cors_block(self, platform_main_tf):
        """genmedia storage bucket must define a cors configuration block."""
        assert 'resource "google_storage_bucket" "genmedia"' in platform_main_tf
        assert "cors {" in platform_main_tf

    def test_genmedia_bucket_cors_origin_has_no_wildcard(self, platform_main_tf):
        """genmedia storage bucket CORS origin must NOT contain wildcard '*'."""
        assert 'origin          = ["*"]' not in platform_main_tf, (
            "Requirement R4/F16 violation: Wildcard origin ['*'] still present in platform/main.tf"
        )

    def test_genmedia_bucket_cors_origin_uses_frontend_url(self, platform_main_tf):
        """genmedia storage bucket CORS origin must be bound to frontend_url."""
        has_frontend_ref = (
            "local.frontend_url" in platform_main_tf
            or "var.frontend_url" in platform_main_tf
        )
        assert has_frontend_ref, "GCS bucket cors origin does not reference frontend_url"

    def test_platform_backend_env_vars_include_cors_origins_and_frontend_url(self, platform_main_tf):
        """backend_env_vars must contain both CORS_ORIGINS and FRONTEND_URL to avoid startup crash."""
        assert '"CORS_ORIGINS"' in platform_main_tf
        assert '"FRONTEND_URL"' in platform_main_tf, (
            "FRONTEND_URL must be injected in backend_env_vars to ensure backwards compatibility"
        )

    def test_terraform_validate_platform_module_succeeds(self):
        """terraform validate executes cleanly with exit code 0."""
        res = subprocess.run(
            ["terraform", f"-chdir={PLATFORM_MODULE_DIR}", "validate", "-no-color"],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"terraform validate failed:\n{res.stderr}\n{res.stdout}"
        assert "The configuration is valid." in res.stdout
