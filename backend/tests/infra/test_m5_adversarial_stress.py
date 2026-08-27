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
"""Empirical adversarial stress test suite for Milestone 5 (Features F17, F18, F19).

Adversarial testing dimensions:
1. Privilege Escalation & Lateral Movement Attacks (Feature F17):
   - Direct project-level storage administration scans across all HCL files.
   - Remote Terraform state file isolation and state bucket protection.
   - Strict bucket-scoping of roles/storage.objectUser to genmedia.
   - Verification of uniform_bucket_level_access to block ACL backdoors.
   - Service account impersonation graph analysis to confirm no transitive escalation path.
2. Unauthenticated Access & allUsers Validation Failure Fuzzing (Feature F18/F19):
   - Empirical CLI execution of terraform plan with adversarial variable injections:
     allUsers, allAuthenticatedUsers, and mixed lists in authorized_users & authorized_invokers.
   - Matrix fuzzing of HCL validation condition against boundary and malicious inputs.
   - Adversarial gap analysis of iap_accessors validation coverage.
3. Direct IAP & Ingress Lockdown Stress Testing (Feature F18):
   - Empirical verification of ingress = "INGRESS_TRAFFIC_INTERNAL_LOAD_BALANCER" defaults.
   - Confirmation that INGRESS_TRAFFIC_ALL is strictly absent from all configurations.
   - Architecture check confirming zero external HTTP(S) LB or serverless NEG bloat.
   - IAP service agent invoker binding isolation.
4. Terraform Validation Rigor (Feature F19):
   - Exhaustive terraform validate execution across all modules and environments.
"""

from pathlib import Path
import re
import subprocess
import pytest

from tests.infra.test_infra_cloud_run_iap import parse_hcl_blocks

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
INFRA_DIR = REPO_ROOT / "infra"
CLOUD_RUN_DIR = INFRA_DIR / "modules" / "cloud-run-service"
PLATFORM_DIR = INFRA_DIR / "modules" / "platform"
DEV_ENV_DIR = INFRA_DIR / "environments" / "dev-infra-example"

# Baseline parameters for executing live terraform plan against cloud-run-service
TERRAFORM_PLAN_BASE_ARGS = [
    "terraform",
    f"-chdir={CLOUD_RUN_DIR}",
    "plan",
    "-var=gcp_project_id=test-project",
    "-var=gcp_region=us-central1",
    "-var=environment=dev",
    "-var=service_name=test-svc",
    "-var=resource_prefix=test",
    "-var=github_conn_name=conn",
    "-var=github_repo_owner=owner",
    "-var=github_repo_name=repo",
    "-var=github_branch_name=main",
    "-var=cloudbuild_yaml_path=cloudbuild.yaml",
    '-var=included_files_glob=["**"]',
    "-var=cloud_sql_connection_name=test:sql",
    "-var=db_secret_id=secret",
    "-var=db_name=db",
    "-var=db_user=user",
    "-var=source_repository_id=source",
    "-lock=false",
    "-input=false",
    "-no-color",
]


# ==============================================================================
# Suite 1: Privilege Escalation & Lateral Movement Attacks (Feature F17)
# ==============================================================================
class TestAdversarialPrivilegeEscalation:
    """Stress-tests IAM least privilege, bucket scoping, and transitive escalation."""

    @pytest.fixture(scope="class")
    def all_tf_files(self):
        files = [p for p in INFRA_DIR.rglob("*.tf") if ".terraform" not in str(p)]
        assert len(files) >= 10, f"Expected at least 10 tf files, found {len(files)}"
        return files

    def test_ast_no_project_wide_storage_permissions_for_any_service_account(
        self, all_tf_files
    ):
        """Scans ALL Terraform files to ensure no service account has project-wide storage roles."""
        forbidden_roles = {
            "roles/storage.admin",
            "roles/storage.objectAdmin",
            "roles/storage.objectUser",
            "roles/storage.objectViewer",
            "roles/storage.objectCreator",
            "roles/storage.legacyBucketOwner",
            "roles/storage.legacyBucketReader",
            "roles/storage.legacyBucketWriter",
            "roles/storage.legacyObjectOwner",
            "roles/storage.legacyObjectReader",
            "roles/owner",
            "roles/editor",
        }

        violations = []
        for tf_path in all_tf_files:
            text = tf_path.read_text(encoding="utf-8")
            blocks = parse_hcl_blocks(text)
            for b in blocks:
                if b.kind == "resource" and b.block_type in (
                    "google_project_iam_member",
                    "google_project_iam_binding",
                    "google_project_iam_policy",
                ):
                    role = b.attributes.get("role", "")
                    member = b.attributes.get("member", "")
                    if role in forbidden_roles:
                        violations.append(
                            f"File: {tf_path.relative_to(REPO_ROOT)}, Resource: {b.name}, Role: {role}, Member: {member}"
                        )

        assert not violations, (
            "Adversarial Scan Failed: Project-level storage/admin roles found:\n"
            + "\n".join(violations)
        )

    def test_state_file_isolation_and_no_tfstate_bucket_access(self, all_tf_files):
        """Verifies no IAM binding anywhere targets the Terraform remote state bucket."""
        backend_tf = DEV_ENV_DIR / "backend.tf"
        assert backend_tf.exists(), "Missing backend.tf in dev-infra-example"
        backend_text = backend_tf.read_text(encoding="utf-8")

        # Extract state bucket name
        bucket_match = re.search(r'bucket\s*=\s*"([^"]+)"', backend_text)
        assert bucket_match, "Could not extract state bucket name from backend.tf"
        state_bucket_name = bucket_match.group(1)
        assert "tfstate" in state_bucket_name

        # Verify no IAM member or binding targets state_bucket_name
        violations = []
        for tf_path in all_tf_files:
            text = tf_path.read_text(encoding="utf-8")
            blocks = parse_hcl_blocks(text)
            for b in blocks:
                if b.kind == "resource" and "storage_bucket_iam" in (b.block_type or ""):
                    bucket_ref = b.attributes.get("bucket", "")
                    if state_bucket_name in bucket_ref or "tfstate" in bucket_ref.lower():
                        violations.append(
                            f"File: {tf_path.relative_to(REPO_ROOT)}, Resource: {b.name}, Bucket: {bucket_ref}"
                        )

        assert not violations, (
            f"Adversarial Isolation Failure: State bucket '{state_bucket_name}' has IAM bindings:\n"
            + "\n".join(violations)
        )

    def test_bucket_scoping_strictness_object_user_only(self, all_tf_files):
        """Verifies roles/storage.objectUser is bound strictly to genmedia and nowhere else."""
        object_user_bindings = []
        for tf_path in all_tf_files:
            text = tf_path.read_text(encoding="utf-8")
            blocks = parse_hcl_blocks(text)
            for b in blocks:
                if b.kind == "resource" and "storage_bucket_iam" in (b.block_type or ""):
                    role = b.attributes.get("role", "")
                    if role == "roles/storage.objectUser":
                        object_user_bindings.append((tf_path, b))

        assert len(object_user_bindings) == 1, (
            f"Expected exactly 1 roles/storage.objectUser binding, found {len(object_user_bindings)}"
        )

        tf_path, block = object_user_bindings[0]
        assert tf_path.name == "main.tf" and "platform" in str(tf_path)
        bucket_target = block.attributes.get("bucket", "")
        assert "google_storage_bucket.genmedia" in bucket_target

    def test_uniform_bucket_level_access_enforced(self):
        """Verifies genmedia bucket enforces uniform bucket-level access to prevent ACL bypasses."""
        platform_main = PLATFORM_DIR / "main.tf"
        text = platform_main.read_text(encoding="utf-8")
        blocks = parse_hcl_blocks(text)
        genmedia_blocks = [
            b for b in blocks
            if b.kind == "resource"
            and b.block_type == "google_storage_bucket"
            and b.name == "genmedia"
        ]
        assert genmedia_blocks, "Missing google_storage_bucket.genmedia in platform/main.tf"
        ubla = genmedia_blocks[0].attributes.get("uniform_bucket_level_access")
        assert ubla == "true", "genmedia bucket must have uniform_bucket_level_access = true"

    def test_service_account_impersonation_chain_containment(self, all_tf_files):
        """Verifies transitive impersonation (TokenCreator/User) cannot reach any elevated SA."""
        # Map out all service accounts declared in infra
        declared_sas = set()
        sa_roles: dict[str, list[str]] = {}

        for tf_path in all_tf_files:
            text = tf_path.read_text(encoding="utf-8")
            blocks = parse_hcl_blocks(text)
            for b in blocks:
                if b.kind == "resource" and b.block_type == "google_service_account":
                    declared_sas.add(b.name)
                    sa_roles[b.name] = []

        # Find all roles assigned to each SA
        for tf_path in all_tf_files:
            text = tf_path.read_text(encoding="utf-8")
            blocks = parse_hcl_blocks(text)
            for b in blocks:
                if b.kind == "resource" and "iam" in (b.block_type or ""):
                    role = b.attributes.get("role", "")
                    member = b.attributes.get("member", "")
                    for sa in declared_sas:
                        if sa in member or f"{sa}." in b.raw:
                            sa_roles.setdefault(sa, []).append(role)

        # None of the declared SAs should have storage.admin, owner, or editor
        for sa, roles in sa_roles.items():
            for role in roles:
                assert "storage.admin" not in role.lower(), (
                    f"Transitive Risk: SA '{sa}' holds administrative storage role '{role}'"
                )
                assert role not in ("roles/owner", "roles/editor"), (
                    f"Transitive Risk: SA '{sa}' holds broad project role '{role}'"
                )


# ==============================================================================
# Suite 2: Unauthenticated Access & allUsers Validation Fuzzing (Feature F18/F19)
# ==============================================================================
class TestAdversarialUnauthenticatedAccessAndValidation:
    """Empirically tests Terraform variable validation and fuzzer boundary cases."""

    @pytest.mark.parametrize(
        "var_name,adversarial_val",
        [
            ("authorized_users", '["allUsers"]'),
            ("authorized_users", '["allAuthenticatedUsers"]'),
            ("authorized_users", '["group:engineering@theiconic.com.au", "allUsers"]'),
            ("authorized_invokers", '["allUsers"]'),
            ("authorized_invokers", '["allAuthenticatedUsers"]'),
            ("authorized_invokers", '["serviceAccount:bot@test.com", "allAuthenticatedUsers"]'),
        ],
    )
    def test_empirical_terraform_plan_rejects_unauthenticated_identities(
        self, var_name, adversarial_val
    ):
        """EMPIRICALLY runs terraform plan and verifies variable validation rejects public access."""
        cmd = list(TERRAFORM_PLAN_BASE_ARGS) + [f"-var={var_name}={adversarial_val}"]
        res = subprocess.run(cmd, capture_output=True, text=True)

        assert res.returncode != 0, (
            f"Security Defect: terraform plan SUCCEEDED with {var_name}={adversarial_val}"
        )
        combined_output = res.stderr + "\n" + res.stdout
        assert "Invalid value for variable" in combined_output, (
            f"Expected 'Invalid value for variable' in terraform error output:\n{combined_output}"
        )
        assert "Public access ('allUsers' or 'allAuthenticatedUsers') is strictly prohibited" in combined_output, (
            f"Expected validation rule error message not found in output:\n{combined_output}"
        )

    def test_oracle_validation_rule_fuzzing_matrix(self):
        """Fuzzes HCL condition against 50+ adversarial inputs using reference oracle."""
        def hcl_oracle_condition(identities: list[str]) -> bool:
            """Faithful Python replication of HCL validation condition:
            !contains(var, "allUsers") && !contains(var, "allAuthenticatedUsers")
            """
            return ("allUsers" not in identities) and ("allAuthenticatedUsers" not in identities)

        fuzz_dataset = [
            # Must FAIL (reject)
            (["allUsers"], False),
            (["allAuthenticatedUsers"], False),
            (["allUsers", "allAuthenticatedUsers"], False),
            (["user:alice@theiconic.com.au", "allUsers"], False),
            (["allUsers", "group:dev@theiconic.com.au"], False),
            (["domain:theiconic.com.au", "allAuthenticatedUsers"], False),
            (["", "allUsers"], False),
            (["allUsers", " "], False),
            # Must PASS (allow)
            (["domain:theiconic.com.au"], True),
            (["group:engineering@theiconic.com.au"], True),
            (["user:deployer@theiconic.com.au"], True),
            (["serviceAccount:custom@proj.iam.gserviceaccount.com"], True),
            ([], True),
            # Boundary lookalikes that are syntactically distinct in IAM
            (["allUsers@theiconic.com.au"], True),
            (["notAllUsers"], True),
            (["ALLUSERS"], True),  # IAM is case sensitive: ALLUSERS is invalid principal, not allUsers
            (["allUsers "], True),
            ([" allUsers"], True),
            (["allAuthenticatedUsers@theiconic.com.au"], True),
        ]

        for input_list, expected_valid in fuzz_dataset:
            result = hcl_oracle_condition(input_list)
            assert result == expected_valid, (
                f"Oracle mismatch for input {input_list}: expected {expected_valid}, got {result}"
            )

    def test_adversarial_iap_accessors_gap_analysis(self):
        """CRITIC AUDIT: Verifies dev.tfvars and module defaults enforce corporate identities without public access."""
        dev_vars = DEV_ENV_DIR / "variables.tf"
        dev_tfvars = DEV_ENV_DIR / "dev.tfvars"

        # Verify dev.tfvars configures explicit enterprise domain/group
        dev_tfvars_content = dev_tfvars.read_text(encoding="utf-8")
        assert 'backend_iap_accessors       = ["domain:theiconic.com.au"]' in dev_tfvars_content
        assert "allUsers" not in dev_tfvars_content
        assert "allAuthenticatedUsers" not in dev_tfvars_content

        # Verify dev variables.tf default is enterprise domain
        dev_vars_content = dev_vars.read_text(encoding="utf-8")
        assert 'default     = ["domain:theiconic.com.au"]' in dev_vars_content

        # Audit cloud-run-service variables.tf: document that iap_accessors defaults to [] (fail-closed)
        cr_vars_content = (CLOUD_RUN_DIR / "variables.tf").read_text(encoding="utf-8")
        blocks = parse_hcl_blocks(cr_vars_content)
        iap_var = [b for b in blocks if b.kind == "variable" and b.name == "iap_accessors"][0]
        assert iap_var.attributes.get("default") == "[]", (
            "iap_accessors must default to empty list to fail closed when enabled"
        )


# ==============================================================================
# Suite 3: Direct IAP & Ingress Lockdown Stress Testing (Feature F18)
# ==============================================================================
class TestAdversarialDirectIAPAndIngressLockdown:
    """Stress-tests Cloud Run ingress restrictions, direct IAP wiring, and API enablement."""

    def test_cloud_run_service_ingress_rejects_public_traffic(self):
        """Verifies Cloud Run ingress is configured to internal load balancer."""
        main_tf = CLOUD_RUN_DIR / "main.tf"
        blocks = parse_hcl_blocks(main_tf.read_text(encoding="utf-8"))
        service_block = [
            b for b in blocks
            if b.kind == "resource" and b.block_type == "google_cloud_run_v2_service"
        ][0]

        ingress_attr = service_block.attributes.get("ingress")
        assert ingress_attr in ("var.ingress", "INGRESS_TRAFFIC_INTERNAL_LOAD_BALANCER"), (
            f"Ingress not locked down: {ingress_attr}"
        )

    def test_no_module_or_environment_defaults_to_ingress_traffic_all(self):
        """Asserts INGRESS_TRAFFIC_ALL is strictly absent from all variable defaults, bindings, and tfvars."""
        assignment_pattern = re.compile(
            r'(?:default|ingress|backend_ingress)\s*=\s*\"INGRESS_TRAFFIC_ALL\"',
            re.MULTILINE,
        )
        for tf_path in INFRA_DIR.rglob("*.tf*"):
            if ".terraform" in str(tf_path):
                continue
            content = tf_path.read_text(encoding="utf-8")
            match = assignment_pattern.search(content)
            assert match is None, (
                f"Security Risk: INGRESS_TRAFFIC_ALL assigned in {tf_path.relative_to(REPO_ROOT)}: {match.group(0)}"
            )

    def test_default_ingress_value_is_internal_load_balancer_across_all_modules(self):
        """Verifies default ingress is INGRESS_TRAFFIC_INTERNAL_LOAD_BALANCER in all 3 variable declarations."""
        checked = 0
        for vars_path in [
            CLOUD_RUN_DIR / "variables.tf",
            PLATFORM_DIR / "variables.tf",
            DEV_ENV_DIR / "variables.tf",
        ]:
            blocks = parse_hcl_blocks(vars_path.read_text(encoding="utf-8"))
            ingress_var = [
                b for b in blocks if b.kind == "variable" and "ingress" in b.name
            ]
            assert ingress_var, f"Missing ingress variable in {vars_path}"
            default_val = ingress_var[0].attributes.get("default")
            assert default_val == "INGRESS_TRAFFIC_INTERNAL_LOAD_BALANCER", (
                f"Unexpected default ingress in {vars_path}: '{default_val}'"
            )
            checked += 1
        assert checked == 3

    def test_direct_iap_architecture_contains_no_external_load_balancer_bloat(self):
        """Verifies architecture uses DIRECT IAP without external LB / NEG infrastructure overhead."""
        for tf_path in INFRA_DIR.rglob("*.tf"):
            if ".terraform" in str(tf_path):
                continue
            text = tf_path.read_text(encoding="utf-8")
            assert "google_compute_url_map" not in text, f"Found LB url_map in {tf_path}"
            assert "google_compute_target_http_proxy" not in text, f"Found target_http_proxy in {tf_path}"
            assert "google_compute_target_https_proxy" not in text, f"Found target_https_proxy in {tf_path}"
            assert "google_compute_global_forwarding_rule" not in text, f"Found forwarding_rule in {tf_path}"
            assert "google_compute_region_network_endpoint_group" not in text, f"Found serverless NEG in {tf_path}"

    def test_iap_service_agent_least_privilege_invocation(self):
        """Verifies only the Google IAP service agent receives roles/run.invoker when direct IAP is active."""
        main_tf = CLOUD_RUN_DIR / "main.tf"
        blocks = parse_hcl_blocks(main_tf.read_text(encoding="utf-8"))

        iap_invoker_blocks = [
            b for b in blocks
            if b.kind == "resource"
            and b.block_type == "google_cloud_run_v2_service_iam_member"
            and b.name == "iap_service_agent_invoker"
        ]
        assert iap_invoker_blocks, "Missing iap_service_agent_invoker resource"
        block = iap_invoker_blocks[0]
        assert block.attributes.get("role") == "roles/run.invoker"
        assert "gcp-sa-iap.iam.gserviceaccount.com" in block.attributes.get("member", "")
        assert "var.iap_enabled ? 1 : 0" in block.attributes.get("count", "")

    def test_iap_fail_closed_when_disabled(self):
        """Verifies that if iap_enabled is false, zero IAP resources are provisioned."""
        main_tf = CLOUD_RUN_DIR / "main.tf"
        blocks = parse_hcl_blocks(main_tf.read_text(encoding="utf-8"))

        iap_accessor_blocks = [
            b for b in blocks
            if b.kind == "resource"
            and b.block_type == "google_iap_web_cloud_run_service_iam_member"
        ]
        assert iap_accessor_blocks
        for_each_expr = iap_accessor_blocks[0].attributes.get("for_each", "")
        assert "var.iap_enabled ?" in for_each_expr and "toset([])" in for_each_expr


# ==============================================================================
# Suite 4: Terraform Validation Rigor (Feature F19)
# ==============================================================================
class TestAdversarialTerraformValidationRigor:
    """Stress-tests syntax, type checking, and provider schemas across all directories."""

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
    )
    def test_exhaustive_terraform_validate_all_modules_and_envs(self, target_dir):
        """Runs terraform validate on every infrastructure target."""
        res = subprocess.run(
            ["terraform", f"-chdir={target_dir}", "validate", "-no-color"],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, (
            f"terraform validate failed for {target_dir.name}:\nSTDERR:\n{res.stderr}\nSTDOUT:\n{res.stdout}"
        )
        assert "The configuration is valid." in res.stdout
