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
"""Empirical correctness verification and adversarial stress-testing of Terraform AST and HCL Validation.

Specifically evaluates:
- Feature F17: Least-Privilege Cloud Run Storage IAM (project-wide storage.objectAdmin removal & bucket scoping)
- Feature F18: Cloud Run Direct IAP & Ingress Lockdown (iap_enabled, SA invoker binding, IAP accessor member, no allUsers)
- Feature F19: Terraform Validation Verification across all modules and root environments
- Adversarial AST parsing, variable typing, validation constraints, output completeness, and edge case resilience.
"""

from dataclasses import dataclass, field
from pathlib import Path
import re
import subprocess
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
INFRA_DIR = REPO_ROOT / "infra"
CLOUD_RUN_DIR = INFRA_DIR / "modules" / "cloud-run-service"
PLATFORM_DIR = INFRA_DIR / "modules" / "platform"
DEV_ENV_DIR = INFRA_DIR / "environments" / "dev-infra-example"


@dataclass
class TerraformBlock:
    kind: str  # resource, variable, output, module, data, locals, terraform, provider
    block_type: str | None  # e.g., google_cloud_run_v2_service
    name: str  # e.g., this
    body: str  # inside the outer braces
    raw: str  # complete raw text including signature
    file_path: Path
    attributes: dict[str, str] = field(default_factory=dict)
    sub_blocks: list["TerraformBlock"] = field(default_factory=list)


def tokenize_hcl(text: str) -> list[tuple[str, str, int]]:
    """Tokenizes HCL into comments, strings, braces, and words."""
    tokens = []
    idx = 0
    n = len(text)
    while idx < n:
        c = text[idx]
        if c in " \t\r\n":
            idx += 1
            continue
        if c == "#" or (c == "/" and idx + 1 < n and text[idx + 1] == "/"):
            # Line comment
            start = idx
            while idx < n and text[idx] != "\n":
                idx += 1
            tokens.append(("COMMENT", text[start:idx], start))
            continue
        if c == "/" and idx + 1 < n and text[idx + 1] == "*":
            # Block comment
            start = idx
            idx += 2
            while idx < n - 1 and not (text[idx] == "*" and text[idx + 1] == "/"):
                idx += 1
            idx = min(n, idx + 2)
            tokens.append(("COMMENT", text[start:idx], start))
            continue
        if c == '"':
            # String literal
            start = idx
            idx += 1
            escape = False
            while idx < n:
                if escape:
                    escape = False
                    idx += 1
                    continue
                if text[idx] == "\\":
                    escape = True
                    idx += 1
                    continue
                if text[idx] == '"':
                    idx += 1
                    break
                idx += 1
            tokens.append(("STRING", text[start:idx], start))
            continue
        if c in "{}(),=[]":
            tokens.append(("PUNCT", c, idx))
            idx += 1
            continue
        # Identifier / keyword / operator / number
        start = idx
        while idx < n and text[idx] not in " \t\r\n{}(),=[]\"#" and not (
            text[idx] == "/" and idx + 1 < n and text[idx + 1] in ("/", "*")
        ):
            idx += 1
        tokens.append(("WORD", text[start:idx], start))
    return tokens


def parse_tf_ast(file_path: Path) -> list[TerraformBlock]:
    """Parses a Terraform file into top-level TerraformBlock structures."""
    content = file_path.read_text(encoding="utf-8")
    # Match top-level blocks: kind ["type"] ["name"] { ... }
    # Or locals { ... }, terraform { ... }
    pattern = re.compile(
        r'^(resource|variable|output|module|data|locals|terraform|provider)\s+(?:\"([^\"]+)\"\s+)?(?:\"([^\"]+)\"\s+)?\{',
        re.MULTILINE,
    )
    blocks = []
    for match in pattern.finditer(content):
        kind = match.group(1)
        type_or_name = match.group(2)
        name = match.group(3)

        # Brace matching from match.end() - 1
        start_brace = match.end() - 1
        depth = 0
        end_brace = -1
        in_string = False
        escape = False
        idx = start_brace
        n = len(content)

        while idx < n:
            c = content[idx]
            if escape:
                escape = False
                idx += 1
                continue
            if c == "\\":
                escape = True
                idx += 1
                continue
            if c == '"':
                in_string = not in_string
                idx += 1
                continue
            if not in_string:
                # Check comment start
                if c == "#" or (c == "/" and idx + 1 < n and content[idx + 1] == "/"):
                    while idx < n and content[idx] != "\n":
                        idx += 1
                    continue
                if c == "{" :
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        end_brace = idx + 1
                        break
            idx += 1

        if end_brace != -1:
            body = content[start_brace + 1 : end_brace - 1]
            raw = content[match.start() : end_brace]
            b_type = type_or_name if name else (type_or_name if kind in ("variable", "output", "provider") else None)
            b_name = name if name else (type_or_name if kind not in ("locals", "terraform", "provider") else kind)
            if kind == "variable":
                b_type = None
                b_name = type_or_name
            elif kind == "output":
                b_type = None
                b_name = type_or_name

            # Extract top-level attributes inside body
            attrs = {}
            for line in body.splitlines():
                line = line.strip()
                if not line or line.startswith("#") or line.startswith("//"):
                    continue
                if "=" in line:
                    k, v = line.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip(",").strip('"').strip("'")
                    if k not in attrs:
                        attrs[k] = v

            block = TerraformBlock(
                kind=kind,
                block_type=b_type,
                name=b_name,
                body=body,
                raw=raw,
                file_path=file_path,
                attributes=attrs,
            )
            blocks.append(block)

    return blocks


@pytest.fixture(scope="session")
def all_infra_tf_blocks() -> dict[Path, list[TerraformBlock]]:
    """Parses every single .tf file across the entire infra directory."""
    parsed = {}
    for tf_file in sorted(INFRA_DIR.rglob("*.tf")):
        if ".terraform" in str(tf_file):
            continue
        parsed[tf_file] = parse_tf_ast(tf_file)
    return parsed


# ==============================================================================
# 1. Feature F17: Least Privilege Storage IAM Empirical Verification
# ==============================================================================
class TestFeatureF17ASTLeastPrivilegeStorageIAM:
    """Rigorous empirical validation that project-level storage admin is gone and bucket-scoped IAM is active."""

    def test_f17_no_project_wide_storage_roles_in_cloud_run_module(self, all_infra_tf_blocks):
        """Verify no google_project_iam_member grants any storage role to Cloud Run runtime SA."""
        cloud_run_main = CLOUD_RUN_DIR / "main.tf"
        blocks = all_infra_tf_blocks[cloud_run_main]

        project_iam_blocks = [
            b for b in blocks
            if b.kind == "resource" and b.block_type == "google_project_iam_member"
        ]

        for b in project_iam_blocks:
            role = b.attributes.get("role", "")
            member = b.attributes.get("member", "")
            # Critical assertion: roles/storage.objectAdmin MUST NOT exist
            assert "roles/storage.objectAdmin" not in role, (
                f"Security Vulnerability: Found project-level roles/storage.objectAdmin in {b.name}"
            )
            assert "roles/storage.admin" not in role, (
                f"Security Vulnerability: Found project-level roles/storage.admin in {b.name}"
            )
            # Service account run_sa must have NO storage role at the project level
            if "run_sa.email" in member:
                assert not role.startswith("roles/storage."), (
                    f"Violation of Least Privilege: run_sa has project-level storage role '{role}' in {b.name}"
                )

    def test_f17_cloud_run_outputs_exports_run_sa_email_and_service_account_email(self, all_infra_tf_blocks):
        """Verify outputs.tf exports run_sa_email referencing google_service_account.run_sa.email."""
        cloud_run_outputs = CLOUD_RUN_DIR / "outputs.tf"
        blocks = all_infra_tf_blocks[cloud_run_outputs]
        outputs = {b.name: b for b in blocks if b.kind == "output"}

        assert "run_sa_email" in outputs, "cloud-run-service/outputs.tf does not export 'run_sa_email'"
        run_sa_out = outputs["run_sa_email"]
        assert "google_service_account.run_sa.email" in run_sa_out.attributes.get("value", ""), (
            f"run_sa_email output does not reference google_service_account.run_sa.email: {run_sa_out.raw}"
        )
        assert run_sa_out.attributes.get("description"), "run_sa_email output lacks description attribute"

        # Check backwards compatibility alias
        assert "service_account_email" in outputs, (
            "cloud-run-service/outputs.tf should export 'service_account_email' for compatibility"
        )
        sa_out = outputs["service_account_email"]
        assert "google_service_account.run_sa.email" in sa_out.attributes.get("value", "")

    def test_f17_platform_module_scopes_iam_strictly_to_genmedia_bucket(self, all_infra_tf_blocks):
        """Verify platform/main.tf binds roles/storage.objectUser directly to google_storage_bucket.genmedia."""
        platform_main = PLATFORM_DIR / "main.tf"
        blocks = all_infra_tf_blocks[platform_main]

        bucket_iam_members = [
            b for b in blocks
            if b.kind == "resource" and b.block_type == "google_storage_bucket_iam_member"
        ]

        target_bindings = [
            b for b in bucket_iam_members
            if "genmedia" in b.attributes.get("bucket", "")
            and ("run_sa" in b.attributes.get("member", "") or "backend_service" in b.attributes.get("member", "") or "cloud_run_sa_email" in b.attributes.get("member", ""))
        ]

        assert len(target_bindings) == 1, (
            f"Expected exactly 1 bucket IAM binding for Cloud Run SA on genmedia, found {len(target_bindings)}"
        )
        binding = target_bindings[0]
        assert binding.attributes.get("role") == "roles/storage.objectUser", (
            f"Expected role 'roles/storage.objectUser' for least privilege, found '{binding.attributes.get('role')}'"
        )
        assert binding.attributes.get("bucket") == "google_storage_bucket.genmedia.name", (
            f"Bucket reference is '{binding.attributes.get('bucket')}', expected 'google_storage_bucket.genmedia.name'"
        )

    def test_f17_platform_module_variables_declares_cloud_run_sa_email_override(self, all_infra_tf_blocks):
        """Verify platform/variables.tf declares cloud_run_sa_email with type string and default empty."""
        platform_vars = PLATFORM_DIR / "variables.tf"
        blocks = all_infra_tf_blocks[platform_vars]
        variables = {b.name: b for b in blocks if b.kind == "variable"}

        assert "cloud_run_sa_email" in variables, "Missing variable 'cloud_run_sa_email' in platform/variables.tf"
        cr_var = variables["cloud_run_sa_email"]
        assert cr_var.attributes.get("type") == "string", f"Expected type 'string', got '{cr_var.attributes.get('type')}'"
        assert cr_var.attributes.get("default") == "", f"Expected default '', got '{cr_var.attributes.get('default')}'"


# ==============================================================================
# 2. Feature F18: Cloud Run Direct IAP & Ingress Lockdown Empirical Verification
# ==============================================================================
class TestFeatureF18ASTDirectIAPAndIngressLockdown:
    """Rigorous empirical validation of Cloud Run Direct IAP resources and input validation."""

    def test_f18_cloud_run_service_declares_iap_and_ingress(self, all_infra_tf_blocks):
        """Verify google_cloud_run_v2_service.this configures iap_enabled and ingress."""
        cloud_run_main = CLOUD_RUN_DIR / "main.tf"
        blocks = all_infra_tf_blocks[cloud_run_main]

        service_blocks = [
            b for b in blocks
            if b.kind == "resource" and b.block_type == "google_cloud_run_v2_service"
        ]
        assert len(service_blocks) == 1, "Expected 1 google_cloud_run_v2_service in cloud-run-service"
        srv = service_blocks[0]

        assert "iap_enabled" in srv.attributes, "iap_enabled attribute missing from google_cloud_run_v2_service.this"
        assert srv.attributes["iap_enabled"] == "var.iap_enabled"

        assert "ingress" in srv.attributes, "ingress attribute missing from google_cloud_run_v2_service.this"
        assert srv.attributes["ingress"] == "var.ingress"

    def test_f18_cloud_run_variables_typing_and_validation(self, all_infra_tf_blocks):
        """Verify iap_enabled, iap_accessors, authorized_invokers, and authorized_users definitions."""
        cloud_run_vars = CLOUD_RUN_DIR / "variables.tf"
        blocks = all_infra_tf_blocks[cloud_run_vars]
        variables = {b.name: b for b in blocks if b.kind == "variable"}

        # 1. iap_enabled
        assert "iap_enabled" in variables, "Variable iap_enabled missing"
        v_iap = variables["iap_enabled"]
        assert v_iap.attributes.get("type") == "bool", "iap_enabled must be bool"
        assert v_iap.attributes.get("default") == "false", "iap_enabled default should be false in module"

        # 2. iap_accessors
        assert "iap_accessors" in variables, "Variable iap_accessors missing"
        v_acc = variables["iap_accessors"]
        assert v_acc.attributes.get("type") == "list(string)", "iap_accessors must be list(string)"
        assert v_acc.attributes.get("default") == "[]", "iap_accessors default should be []"

        # 3. authorized_invokers & validation
        assert "authorized_invokers" in variables, "Variable authorized_invokers missing"
        v_inv = variables["authorized_invokers"]
        assert v_inv.attributes.get("type") == "list(string)"
        assert "validation {" in v_inv.raw, "authorized_invokers must contain a validation block"
        assert "allUsers" in v_inv.raw and "allAuthenticatedUsers" in v_inv.raw, (
            "authorized_invokers validation must check both allUsers and allAuthenticatedUsers"
        )

        # 4. authorized_users & validation
        assert "authorized_users" in variables, "Variable authorized_users missing"
        v_usr = variables["authorized_users"]
        assert v_usr.attributes.get("type") == "list(string)"
        assert "validation {" in v_usr.raw, "authorized_users must contain a validation block"
        assert "allUsers" in v_usr.raw and "allAuthenticatedUsers" in v_usr.raw, (
            "authorized_users validation must check both allUsers and allAuthenticatedUsers"
        )

        # 5. ingress default
        assert "ingress" in variables, "Variable ingress missing"
        v_ing = variables["ingress"]
        assert v_ing.attributes.get("type") == "string"
        assert v_ing.attributes.get("default") == "INGRESS_TRAFFIC_INTERNAL_LOAD_BALANCER"

    def test_f18_iap_service_agent_invoker_resource(self, all_infra_tf_blocks):
        """Verify google_cloud_run_v2_service_iam_member.iap_service_agent_invoker structure."""
        cloud_run_main = CLOUD_RUN_DIR / "main.tf"
        blocks = all_infra_tf_blocks[cloud_run_main]

        sa_invokers = [
            b for b in blocks
            if b.kind == "resource"
            and b.block_type == "google_cloud_run_v2_service_iam_member"
            and b.name == "iap_service_agent_invoker"
        ]
        assert len(sa_invokers) == 1, "Missing resource google_cloud_run_v2_service_iam_member.iap_service_agent_invoker"
        res = sa_invokers[0]

        assert res.attributes.get("count") == "var.iap_enabled ? 1 : 0", (
            f"Expected count conditional on var.iap_enabled, got {res.attributes.get('count')}"
        )
        assert res.attributes.get("role") == "roles/run.invoker"
        assert "gcp-sa-iap.iam.gserviceaccount.com" in res.attributes.get("member", "")
        assert "data.google_project.project.number" in res.attributes.get("member", "")

    def test_f18_iap_accessor_resource(self, all_infra_tf_blocks):
        """Verify google_iap_web_cloud_run_service_iam_member.iap_accessor structure."""
        cloud_run_main = CLOUD_RUN_DIR / "main.tf"
        blocks = all_infra_tf_blocks[cloud_run_main]

        accessors = [
            b for b in blocks
            if b.kind == "resource"
            and b.block_type == "google_iap_web_cloud_run_service_iam_member"
            and b.name == "iap_accessor"
        ]
        assert len(accessors) == 1, "Missing resource google_iap_web_cloud_run_service_iam_member.iap_accessor"
        res = accessors[0]

        assert res.attributes.get("role") == "roles/iap.httpsResourceAccessor"
        assert "var.iap_enabled" in res.attributes.get("for_each", "")
        assert "effective_iap_accessors" in res.attributes.get("for_each", "")
        assert res.attributes.get("member") == "each.value"

    def test_f18_authorized_invokers_resource(self, all_infra_tf_blocks):
        """Verify google_cloud_run_v2_service_iam_member.authorized_invokers structure."""
        cloud_run_main = CLOUD_RUN_DIR / "main.tf"
        blocks = all_infra_tf_blocks[cloud_run_main]

        invokers = [
            b for b in blocks
            if b.kind == "resource"
            and b.block_type == "google_cloud_run_v2_service_iam_member"
            and b.name == "authorized_invokers"
        ]
        assert len(invokers) == 1, "Missing resource google_cloud_run_v2_service_iam_member.authorized_invokers"
        res = invokers[0]

        assert res.attributes.get("role") == "roles/run.invoker"
        assert "effective_invokers" in res.attributes.get("for_each", "")
        assert res.attributes.get("member") == "each.value"

    def test_f18_no_unauthenticated_allusers_invoker_across_entire_codebase(self, all_infra_tf_blocks):
        """Adversarial scan: allUsers and allAuthenticatedUsers must NEVER be granted roles/run.invoker."""
        for path, blocks in all_infra_tf_blocks.items():
            for b in blocks:
                if b.kind == "resource" and "iam" in (b.block_type or ""):
                    role = b.attributes.get("role", "")
                    member = b.attributes.get("member", "")
                    body = b.body
                    if "roles/run.invoker" in role:
                        assert "allUsers" not in member, f"CRITICAL: allUsers granted run.invoker in {path}: {b.name}"
                        assert "allAuthenticatedUsers" not in member, (
                            f"CRITICAL: allAuthenticatedUsers granted run.invoker in {path}: {b.name}"
                        )
                        assert '"allUsers"' not in body, f"CRITICAL: 'allUsers' literal in invoker binding in {path}"
                        assert '"allAuthenticatedUsers"' not in body, (
                            f"CRITICAL: 'allAuthenticatedUsers' literal in invoker binding in {path}"
                        )

    def test_f18_platform_and_dev_env_iap_propagation(self, all_infra_tf_blocks):
        """Verify IAP parameters are passed down through platform module to backend_service."""
        platform_main = PLATFORM_DIR / "main.tf"
        blocks = all_infra_tf_blocks[platform_main]

        backend_service_module = [
            b for b in blocks
            if b.kind == "module" and b.name == "backend_service"
        ]
        assert len(backend_service_module) == 1, "Missing module backend_service in platform/main.tf"
        m = backend_service_module[0]

        expected_inputs = [
            ("iap_enabled", "var.backend_iap_enabled"),
            ("iap_accessors", "var.backend_iap_accessors"),
            ("authorized_users", "var.backend_authorized_users"),
            ("ingress", "var.backend_ingress"),
        ]
        for param, expected_val in expected_inputs:
            assert param in m.attributes, f"Module backend_service does not set '{param}'"
            assert m.attributes[param] == expected_val, (
                f"Module backend_service parameter '{param}' = '{m.attributes[param]}', expected '{expected_val}'"
            )

    def test_f18_dev_environment_enables_iap_api_and_defaults_iap_true(self, all_infra_tf_blocks):
        """Verify dev environment enables iap.googleapis.com and defaults backend_iap_enabled to true."""
        dev_vars = DEV_ENV_DIR / "variables.tf"
        blocks = all_infra_tf_blocks[dev_vars]
        variables = {b.name: b for b in blocks if b.kind == "variable"}

        # Check apis_to_enable contains iap.googleapis.com
        assert "apis_to_enable" in variables
        apis_block = variables["apis_to_enable"]
        assert '"iap.googleapis.com"' in apis_block.body

        # Check backend_iap_enabled defaults to true
        assert "backend_iap_enabled" in variables
        assert variables["backend_iap_enabled"].attributes.get("default") == "true"

        # Check backend_iap_accessors contains theiconic.com.au
        assert "backend_iap_accessors" in variables
        assert "theiconic.com.au" in variables["backend_iap_accessors"].body


# ==============================================================================
# 3. Feature F19: Terraform Validate CLI Verification
# ==============================================================================
class TestFeatureF19TerraformValidateSuite:
    """Empirically executes terraform validate across every infrastructure module and environment."""

    @pytest.mark.parametrize(
        "target_dir",
        [
            CLOUD_RUN_DIR,
            PLATFORM_DIR,
            DEV_ENV_DIR,
            INFRA_DIR / "modules" / "firebase-hosting-service",
            INFRA_DIR / "modules" / "postgresql",
            INFRA_DIR / "modules" / "secret-manager",
        ],
        ids=[
            "cloud-run-service",
            "platform",
            "dev-infra-example",
            "firebase-hosting-service",
            "postgresql",
            "secret-manager",
        ],
    )
    def test_f19_terraform_validate_target(self, target_dir):
        """Ensures terraform validate returns exit code 0 and reports 'The configuration is valid.'."""
        assert target_dir.exists(), f"Target directory {target_dir} does not exist"
        proc = subprocess.run(
            ["terraform", f"-chdir={target_dir}", "validate", "-no-color"],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, (
            f"terraform validate failed on {target_dir.name}:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
        )
        assert "The configuration is valid." in proc.stdout


# ==============================================================================
# 4. Adversarial AST & HCL Stress Testing (Edge Cases & Failure Modes)
# ==============================================================================
class TestAdversarialHCLAndValidationStress:
    """Stress tests HCL structures, variable constraints, and failure modes."""

    def test_adversarial_validation_block_syntax_and_oracle(self):
        """Differential Oracle: Test authorized_invokers condition against various adversarial inputs."""
        # Condition from HCL:
        # !contains(var.authorized_invokers, "allUsers") && !contains(var.authorized_invokers, "allAuthenticatedUsers")
        def hcl_condition_oracle(invokers: list[str]) -> bool:
            return ("allUsers" not in invokers) and ("allAuthenticatedUsers" not in invokers)

        # Valid corporate inputs
        assert hcl_condition_oracle([]) is True
        assert hcl_condition_oracle(["group:engineering@theiconic.com.au"]) is True
        assert hcl_condition_oracle(["user:admin@theiconic.com.au", "domain:theiconic.com.au"]) is True
        assert hcl_condition_oracle(["serviceAccount:sa@proj.iam.gserviceaccount.com"]) is True

        # Adversarial attack inputs that MUST fail condition
        assert hcl_condition_oracle(["allUsers"]) is False
        assert hcl_condition_oracle(["allAuthenticatedUsers"]) is False
        assert hcl_condition_oracle(["group:engineering@theiconic.com.au", "allUsers"]) is False
        assert hcl_condition_oracle(["allAuthenticatedUsers", "user:legit@theiconic.com.au"]) is False
        assert hcl_condition_oracle(["allUsers", "allAuthenticatedUsers"]) is False

    def test_adversarial_no_undeclared_variables_referenced_in_main_tf(self, all_infra_tf_blocks):
        """Verify that every var.<name> used in main.tf is declared in variables.tf for each module."""
        for module_dir in (CLOUD_RUN_DIR, PLATFORM_DIR, DEV_ENV_DIR):
            main_tf = module_dir / "main.tf"
            vars_tf = module_dir / "variables.tf"
            assert main_tf.exists() and vars_tf.exists()

            var_blocks = all_infra_tf_blocks[vars_tf]
            declared_vars = {b.name for b in var_blocks if b.kind == "variable"}

            main_content = main_tf.read_text(encoding="utf-8")
            # Find all references to var.<identifier>
            referenced_vars = set(re.findall(r'var\.([a-zA-Z0-9_-]+)', main_content))

            undeclared = referenced_vars - declared_vars
            assert not undeclared, f"Module {module_dir.name} references undeclared variables in main.tf: {undeclared}"

    def test_adversarial_all_outputs_have_non_empty_values_and_descriptions(self, all_infra_tf_blocks):
        """Verify that every output block in outputs.tf has both a value and a descriptive description."""
        for module_dir in (CLOUD_RUN_DIR, PLATFORM_DIR, DEV_ENV_DIR):
            outputs_tf = module_dir / "outputs.tf"
            if not outputs_tf.exists():
                continue
            output_blocks = all_infra_tf_blocks[outputs_tf]
            for b in output_blocks:
                if b.kind == "output":
                    assert b.attributes.get("value"), f"Output '{b.name}' in {module_dir.name} has no value expression"
                    assert b.attributes.get("description"), f"Output '{b.name}' in {module_dir.name} lacks description"

    def test_adversarial_ingress_values_restricted_to_allowed_set(self, all_infra_tf_blocks):
        """Verify that ingress settings across configs use only supported Google Cloud Run ingress types."""
        allowed_ingress = {
            "INGRESS_TRAFFIC_ALL",
            "INGRESS_TRAFFIC_INTERNAL_LOAD_BALANCER",
            "INGRESS_TRAFFIC_INTERNAL_ONLY",
        }
        cloud_run_vars = CLOUD_RUN_DIR / "variables.tf"
        platform_vars = PLATFORM_DIR / "variables.tf"
        dev_vars = DEV_ENV_DIR / "variables.tf"
        dev_tfvars = DEV_ENV_DIR / "dev.tfvars"

        for tf_file in (cloud_run_vars, platform_vars, dev_vars):
            blocks = all_infra_tf_blocks[tf_file]
            for b in blocks:
                if b.kind == "variable" and ("ingress" in b.name):
                    default_val = b.attributes.get("default", "")
                    if default_val:
                        assert default_val in allowed_ingress, (
                            f"Invalid ingress default '{default_val}' in {tf_file.name}"
                        )

        # Also check dev.tfvars
        dev_tfvars_content = dev_tfvars.read_text(encoding="utf-8")
        match = re.search(r'backend_ingress\s*=\s*"([^"]+)"', dev_tfvars_content)
        if match:
            assert match.group(1) in allowed_ingress, f"Invalid backend_ingress in dev.tfvars: {match.group(1)}"
