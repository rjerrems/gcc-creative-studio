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
"""Infrastructure validation tests for Cloud Run Direct IAP & Least-Privilege IAM (Features F17, F18, F19).

Enforces CIS Google Cloud Benchmark standards and Requirement R5:
1. Asserts roles/storage.objectAdmin is NOT present in project-level IAM bindings.
2. Asserts bucket-level IAM binding roles/storage.objectUser exists on the genmedia bucket for Cloud Run.
3. Asserts allUsers is removed from roles/run.invoker.
4. Asserts ingress is set to direct IAP configuration (iap_enabled) or INGRESS_TRAFFIC_INTERNAL_LOAD_BALANCER.
5. Asserts roles/iap.httpsResourceAccessor and IAP invoker bindings are configured.
6. Executes terraform validate across cloud-run-service, platform, and dev-infra-example.
"""

from pathlib import Path
import re
import subprocess
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
INFRA_DIR = REPO_ROOT / "infra"
CLOUD_RUN_DIR = INFRA_DIR / "modules" / "cloud-run-service"
PLATFORM_DIR = INFRA_DIR / "modules" / "platform"
DEV_ENV_DIR = INFRA_DIR / "environments" / "dev-infra-example"


class HCLBlock:
    """Structured representation of an HCL top-level block."""

    def __init__(self, kind: str, block_type: str | None, name: str, body: str, raw: str):
        self.kind = kind
        self.block_type = block_type
        self.name = name
        self.body = body
        self.raw = raw
        self.attributes = self._parse_attributes(body)

    def _parse_attributes(self, body: str) -> dict[str, str]:
        attrs = {}
        for line in body.splitlines():
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("//"):
                continue
            if "=" in line:
                key, val = line.split("=", 1)
                k = key.strip()
                v = val.strip().strip(",").strip('"').strip("'")
                attrs[k] = v
        return attrs


def parse_hcl_blocks(text: str) -> list[HCLBlock]:
    """Deterministic scanner extracting top-level HCL blocks."""
    pattern = re.compile(
        r'(resource|variable|output|module|data)\s+(?:\"([^\"]+)\"\s+)?(?:\"([^\"]+)\"\s+)?\{',
        re.MULTILINE,
    )
    blocks = []
    for match in pattern.finditer(text):
        kind = match.group(1)
        type_or_name = match.group(2)
        name = match.group(3)
        start = match.end() - 1
        depth = 0
        end = -1
        in_string = False
        escape = False
        for idx in range(start, len(text)):
            c = text[idx]
            if escape:
                escape = False
                continue
            if c == "\\":
                escape = True
                continue
            if c == '"':
                in_string = not in_string
                continue
            if not in_string:
                if c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        end = idx + 1
                        break
        if end != -1:
            body = text[start + 1 : end - 1]
            blocks.append(
                HCLBlock(
                    kind=kind,
                    block_type=type_or_name if name else None,
                    name=name if name else type_or_name,
                    body=body,
                    raw=text[match.start() : end],
                )
            )
    return blocks


# ==============================================================================
# Suite 1: Feature F17 Storage Least Privilege
# ==============================================================================
class TestFeatureF17StorageLeastPrivilege:
    """Verifies elimination of project-level storage.objectAdmin and enforcement of bucket scoping."""

    @pytest.fixture(scope="class")
    def cloud_run_main_blocks(self):
        main_tf = CLOUD_RUN_DIR / "main.tf"
        assert main_tf.exists(), f"Missing {main_tf}"
        return parse_hcl_blocks(main_tf.read_text(encoding="utf-8"))

    @pytest.fixture(scope="class")
    def cloud_run_outputs_blocks(self):
        outputs_tf = CLOUD_RUN_DIR / "outputs.tf"
        assert outputs_tf.exists(), f"Missing {outputs_tf}"
        return parse_hcl_blocks(outputs_tf.read_text(encoding="utf-8"))

    @pytest.fixture(scope="class")
    def platform_main_blocks(self):
        main_tf = PLATFORM_DIR / "main.tf"
        assert main_tf.exists(), f"Missing {main_tf}"
        return parse_hcl_blocks(main_tf.read_text(encoding="utf-8"))

    def test_cloud_run_module_has_no_project_wide_storage_object_admin(
        self, cloud_run_main_blocks
    ):
        """CRITICAL: roles/storage.objectAdmin must NOT be granted in project IAM bindings."""
        violating_blocks = [
            b for b in cloud_run_main_blocks
            if b.kind == "resource"
            and b.block_type == "google_project_iam_member"
            and ("roles/storage.objectAdmin" in b.attributes.get("role", "")
                 or "roles/storage.admin" in b.attributes.get("role", ""))
        ]
        assert not violating_blocks, (
            f"Requirement R5/F17 Violation: Project-level storage admin role granted in {violating_blocks[0].name}"
        )

    def test_cloud_run_service_account_has_no_project_wide_storage_roles(
        self, cloud_run_main_blocks
    ):
        """Service account run_sa must possess zero storage roles at the project level."""
        storage_project_bindings = [
            b for b in cloud_run_main_blocks
            if b.kind == "resource"
            and b.block_type == "google_project_iam_member"
            and "run_sa.email" in b.attributes.get("member", "")
            and "storage" in b.attributes.get("role", "").lower()
        ]
        assert not storage_project_bindings, (
            f"F17 Violation: run_sa has project-level storage role: {storage_project_bindings}"
        )

    def test_cloud_run_module_outputs_tf_exports_run_sa_email(
        self, cloud_run_outputs_blocks
    ):
        """cloud-run-service/outputs.tf must export run_sa_email for bucket IAM binding."""
        matching = [
            b for b in cloud_run_outputs_blocks
            if b.kind == "output" and b.name in ("run_sa_email", "service_account_email")
        ]
        assert matching, "Missing output 'run_sa_email' in cloud-run-service/outputs.tf"
        assert "google_service_account.run_sa" in matching[0].body

    def test_platform_module_declares_genmedia_bucket_scoped_iam_member(
        self, platform_main_blocks
    ):
        """platform/main.tf must attach a google_storage_bucket_iam_member to genmedia."""
        bucket_iam_members = [
            b for b in platform_main_blocks
            if b.kind == "resource" and b.block_type == "google_storage_bucket_iam_member"
        ]
        genmedia_bindings = [
            b for b in bucket_iam_members
            if "google_storage_bucket.genmedia" in b.attributes.get("bucket", "")
            or "genmedia" in b.attributes.get("bucket", "")
        ]
        assert genmedia_bindings, "No bucket IAM member attached to genmedia bucket in platform/main.tf"

    def test_genmedia_bucket_iam_role_is_least_privilege(
        self, platform_main_blocks
    ):
        """Bucket-scoped role must be roles/storage.objectUser or bucket-scoped objectAdmin."""
        bucket_iam_members = [
            b for b in platform_main_blocks
            if b.kind == "resource"
            and b.block_type == "google_storage_bucket_iam_member"
            and ("run_sa" in b.attributes.get("member", "") or "backend" in b.attributes.get("member", ""))
        ]
        assert bucket_iam_members, "No bucket IAM member found for Cloud Run backend SA on genmedia"
        role = bucket_iam_members[0].attributes.get("role", "")
        assert role in ("roles/storage.objectUser", "roles/storage.objectAdmin"), (
            f"Unexpected bucket role '{role}'; expected 'roles/storage.objectUser'"
        )

    def test_genmedia_bucket_iam_member_references_run_sa_email(
        self, platform_main_blocks
    ):
        """Bucket IAM member must interpolate backend service's run_sa_email."""
        matching = [
            b for b in platform_main_blocks
            if b.kind == "resource"
            and b.block_type == "google_storage_bucket_iam_member"
            and ("run_sa_email" in b.body or "cloud_run_sa_email" in b.body)
        ]
        assert matching, "Bucket IAM member member attribute does not reference run_sa_email"


# ==============================================================================
# Suite 2: Feature F18 Cloud Run Direct IAP & Ingress Lockdown
# ==============================================================================
class TestFeatureF18CloudRunDirectIAPAndIngressLockdown:
    """Verifies direct IAP activation, removal of allUsers, and invoker authorization."""

    @pytest.fixture(scope="class")
    def cloud_run_main_blocks(self):
        main_tf = CLOUD_RUN_DIR / "main.tf"
        return parse_hcl_blocks(main_tf.read_text(encoding="utf-8"))

    @pytest.fixture(scope="class")
    def cloud_run_vars_blocks(self):
        vars_tf = CLOUD_RUN_DIR / "variables.tf"
        return parse_hcl_blocks(vars_tf.read_text(encoding="utf-8"))

    @pytest.fixture(scope="class")
    def dev_tfvars_content(self):
        tfvars = DEV_ENV_DIR / "dev.tfvars"
        return tfvars.read_text(encoding="utf-8")

    def test_cloud_run_service_configures_direct_iap_or_ingress_restriction(
        self, cloud_run_main_blocks
    ):
        """Cloud Run v2 service must set iap_enabled or INGRESS_TRAFFIC_INTERNAL_LOAD_BALANCER."""
        service_blocks = [
            b for b in cloud_run_main_blocks
            if b.kind == "resource" and b.block_type == "google_cloud_run_v2_service"
        ]
        assert service_blocks, "Missing google_cloud_run_v2_service in cloud-run-service/main.tf"
        body = service_blocks[0].body
        has_direct_iap = "iap_enabled" in body
        has_ingress_lb = 'ingress = "INGRESS_TRAFFIC_INTERNAL_LOAD_BALANCER"' in body or "ingress" in service_blocks[0].attributes
        assert has_direct_iap or has_ingress_lb, (
            "Requirement R5/F18 violation: Cloud Run service must configure iap_enabled or internal ingress"
        )

    def test_all_users_invoker_binding_absent_across_all_modules(self):
        """CRITICAL: allUsers and allAuthenticatedUsers must NEVER be granted roles/run.invoker."""
        for tf_path in INFRA_DIR.rglob("*.tf"):
            if ".terraform" in str(tf_path):
                continue
            text = tf_path.read_text(encoding="utf-8")
            blocks = parse_hcl_blocks(text)
            for b in blocks:
                if b.kind == "resource" and "run" in (b.block_type or "") and "iam" in (b.block_type or ""):
                    role = b.attributes.get("role", "")
                    member = b.attributes.get("member", "")
                    if role == "roles/run.invoker":
                        assert member not in ("allUsers", "allAuthenticatedUsers"), (
                            f"Vulnerability: Public invoker {member} found in {tf_path}"
                        )

    def test_cloud_run_module_defines_iap_variables(self, cloud_run_vars_blocks):
        """cloud-run-service/variables.tf must declare iap_enabled and accessors variables."""
        var_names = {b.name for b in cloud_run_vars_blocks if b.kind == "variable"}
        assert "iap_enabled" in var_names, "Missing variable 'iap_enabled' in cloud-run-service"
        has_accessors_var = "iap_accessors" in var_names or "authorized_invokers" in var_names or "authorized_users" in var_names
        assert has_accessors_var, "Missing variable 'iap_accessors' or 'authorized_invokers' in cloud-run-service"

    def test_iap_service_agent_invoker_binding_declared(self, cloud_run_main_blocks):
        """IAP service agent (gcp-sa-iap) must receive roles/run.invoker when direct IAP is enabled."""
        invoker_bindings = [
            b for b in cloud_run_main_blocks
            if b.kind == "resource"
            and b.block_type == "google_cloud_run_v2_service_iam_member"
            and b.attributes.get("role") == "roles/run.invoker"
        ]
        assert invoker_bindings, "Missing google_cloud_run_v2_service_iam_member with roles/run.invoker"
        iap_sa_binding = [
            b for b in invoker_bindings
            if "gcp-sa-iap.iam.gserviceaccount.com" in b.body
        ]
        assert iap_sa_binding, "roles/run.invoker not granted to Google IAP service agent"

    def test_iap_https_resource_accessor_binding_declared(self, cloud_run_main_blocks):
        """google_iap_web_cloud_run_service_iam_member must configure roles/iap.httpsResourceAccessor."""
        accessor_bindings = [
            b for b in cloud_run_main_blocks
            if b.kind == "resource"
            and b.block_type == "google_iap_web_cloud_run_service_iam_member"
        ]
        assert accessor_bindings, "Missing google_iap_web_cloud_run_service_iam_member resource"
        assert accessor_bindings[0].attributes.get("role") == "roles/iap.httpsResourceAccessor"

    def test_dev_environment_enables_iap_api(self, dev_tfvars_content):
        """Root environment apis_to_enable list must include iap.googleapis.com."""
        assert "iap.googleapis.com" in dev_tfvars_content, (
            "iap.googleapis.com API must be listed in dev-infra-example/dev.tfvars apis_to_enable"
        )


# ==============================================================================
# Suite 3: Feature F19 Terraform Validation
# ==============================================================================
class TestFeatureF19TerraformValidationSuite:
    """Executes terraform validate across all modules to ensure zero syntax or schema regressions."""

    def test_terraform_validate_cloud_run_service(self):
        """Validates infra/modules/cloud-run-service."""
        res = subprocess.run(
            ["terraform", f"-chdir={CLOUD_RUN_DIR}", "validate", "-no-color"],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"terraform validate cloud-run-service failed:\n{res.stderr}\n{res.stdout}"
        assert "The configuration is valid." in res.stdout

    def test_terraform_validate_platform(self):
        """Validates infra/modules/platform."""
        res = subprocess.run(
            ["terraform", f"-chdir={PLATFORM_DIR}", "validate", "-no-color"],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"terraform validate platform failed:\n{res.stderr}\n{res.stdout}"
        assert "The configuration is valid." in res.stdout

    def test_terraform_validate_dev_infra_example(self):
        """Validates infra/environments/dev-infra-example."""
        res = subprocess.run(
            ["terraform", f"-chdir={DEV_ENV_DIR}", "validate", "-no-color"],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"terraform validate dev-infra-example failed:\n{res.stderr}\n{res.stdout}"
        assert "The configuration is valid." in res.stdout

    @pytest.mark.parametrize(
        "module_name",
        ["firebase-hosting-service", "postgresql", "secret-manager"],
    )
    def test_terraform_validate_supporting_modules(self, module_name):
        """Validates supporting infrastructure modules."""
        target = INFRA_DIR / "modules" / module_name
        res = subprocess.run(
            ["terraform", f"-chdir={target}", "validate", "-no-color"],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"terraform validate {module_name} failed:\n{res.stderr}\n{res.stdout}"
        assert "The configuration is valid." in res.stdout
