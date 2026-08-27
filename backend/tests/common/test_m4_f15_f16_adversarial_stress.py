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
"""Adversarial stress test suite for Frontend Security Headers & Terraform Bucket CORS.

Verifies Features F15 (Frontend Security Headers) and F16 (Storage Bucket CORS):
- Audits frontend/firebase.json headers: validates JSON parsing, exact "source": "**",
  strict CSP, nosniff, DENY, strict-origin-when-cross-origin, Permissions-Policy, HSTS.
  Asserts no conflicting or missing headers across all route blocks.
- Audits frontend/nginx.conf: parses config, asserts 'always;' flag on every 'add_header'
  directive to prevent error pages (404, 50x) from stripping security headers.
- Audits infra/modules/platform/main.tf: inspects google_storage_bucket.genmedia resource
  block, asserting origin contains NO wildcard '*', is strictly [local.frontend_url],
  and permits no dangerous HTTP methods (DELETE, TRACE, CONNECT, or wildcard '*').
- Executes and validates terraform validate across platform module and root dev-infra.
- Executes differential and adversarial oracle verification.
"""

import json
from pathlib import Path
import re
import subprocess
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
FRONTEND_DIR = REPO_ROOT / "frontend"
INFRA_DIR = REPO_ROOT / "infra"
PLATFORM_MODULE_DIR = INFRA_DIR / "modules" / "platform"
DEV_INFRA_DIR = INFRA_DIR / "environments" / "dev-infra-example"


# ==============================================================================
# Suite 1: frontend/firebase.json Adversarial Header Audit (Feature F15)
# ==============================================================================
class TestFirebaseJsonAdversarialAudit:
    """Adversarial validation of frontend/firebase.json security configuration."""

    @pytest.fixture(scope="class")
    def firebase_data(self):
        json_path = FRONTEND_DIR / "firebase.json"
        assert json_path.exists(), f"firebase.json not found at {json_path}"
        content = json_path.read_text(encoding="utf-8")
        try:
            return json.loads(content)
        except json.JSONDecodeError as exc:
            pytest.fail(f"firebase.json contains invalid JSON: {exc}")

    @pytest.fixture(scope="class")
    def global_headers_map(self, firebase_data):
        hosting = firebase_data.get("hosting")
        assert hosting is not None, "firebase.json missing 'hosting' key"
        headers_blocks = hosting.get("headers", [])
        assert isinstance(headers_blocks, list), "'headers' must be a list"

        global_block = next((b for b in headers_blocks if b.get("source") == "**"), None)
        assert global_block is not None, "Missing global headers block with 'source': '**'"
        raw_headers = global_block.get("headers", [])
        assert len(raw_headers) >= 6, f"Expected >= 6 headers in global block, got {len(raw_headers)}"

        header_dict = {}
        for h in raw_headers:
            key = h.get("key")
            val = h.get("value")
            assert key, f"Header entry missing key: {h}"
            assert val, f"Header entry {key} missing value"
            assert key not in header_dict, f"Duplicate header key detected: {key}"
            header_dict[key] = val
        return header_dict

    def test_firebase_json_exact_required_headers_present(self, global_headers_map):
        """Verify all 6 enterprise security headers exist in global route rule."""
        required = [
            "Content-Security-Policy",
            "X-Content-Type-Options",
            "X-Frame-Options",
            "Referrer-Policy",
            "Permissions-Policy",
            "Strict-Transport-Security",
        ]
        for header in required:
            assert header in global_headers_map, f"Missing required security header: {header}"

    def test_firebase_json_x_content_type_options_nosniff(self, global_headers_map):
        """Verify X-Content-Type-Options is strictly 'nosniff'."""
        assert global_headers_map["X-Content-Type-Options"] == "nosniff"

    def test_firebase_json_x_frame_options_deny(self, global_headers_map):
        """Verify X-Frame-Options is strictly 'DENY' (clickjacking defense)."""
        assert global_headers_map["X-Frame-Options"] == "DENY"

    def test_firebase_json_referrer_policy_strict_origin(self, global_headers_map):
        """Verify Referrer-Policy is 'strict-origin-when-cross-origin'."""
        assert (
            global_headers_map["Referrer-Policy"] == "strict-origin-when-cross-origin"
        )

    def test_firebase_json_permissions_policy_restricts_sensitive_features(
        self, global_headers_map
    ):
        """Verify Permissions-Policy disables camera, microphone, and geolocation."""
        policy = global_headers_map["Permissions-Policy"]
        assert "camera=()" in policy, "Permissions-Policy must disable camera=()"
        assert (
            "microphone=()" in policy
        ), "Permissions-Policy must disable microphone=()"
        assert (
            "geolocation=()" in policy
        ), "Permissions-Policy must disable geolocation=()"

    def test_firebase_json_hsts_directives_and_max_age(self, global_headers_map):
        """Verify Strict-Transport-Security enforces long max-age, subdomains, and preload."""
        hsts = global_headers_map["Strict-Transport-Security"]
        match = re.search(r"max-age=(\d+)", hsts)
        assert match is not None, "HSTS missing max-age directive"
        max_age = int(match.group(1))
        assert max_age >= 31536000, f"HSTS max-age must be at least 1 year (31536000), got {max_age}"
        assert "includeSubDomains" in hsts, "HSTS missing includeSubDomains"
        assert "preload" in hsts, "HSTS missing preload"

    def test_firebase_json_csp_strictness_and_anti_tamper(self, global_headers_map):
        """Verify Content-Security-Policy has no dangerous keywords and locks clickjacking/plugins."""
        csp = global_headers_map["Content-Security-Policy"]

        # Disallow unsafe scripts
        assert "'unsafe-eval'" not in csp, "CSP must NOT contain 'unsafe-eval'"
        script_src_match = re.search(r"script-src ([^;]+);", csp)
        assert script_src_match, "CSP missing script-src directive"
        script_src = script_src_match.group(1)
        assert "'unsafe-inline'" not in script_src, "script-src must NOT contain 'unsafe-inline'"
        assert "*" not in script_src.split(), "script-src must NOT contain wildcard '*'"
        assert "http:" not in script_src, "script-src must NOT permit plaintext http:"

        # Verify essential lockdown directives
        assert "default-src 'self'" in csp, "CSP missing default-src 'self'"
        assert "frame-ancestors 'none'" in csp, "CSP missing frame-ancestors 'none'"
        assert "object-src 'none'" in csp, "CSP missing object-src 'none'"
        assert "base-uri 'self'" in csp, "CSP missing base-uri 'self'"
        assert "form-action 'self'" in csp, "CSP missing form-action 'self'"

        # Verify Google authentication and storage sources
        assert "https://accounts.google.com" in csp, "CSP must permit Google Accounts auth"
        assert "https://storage.googleapis.com" in csp, "CSP must permit Cloud Storage"

    def test_firebase_json_no_wildcard_cors_or_conflicting_headers_across_routes(
        self, firebase_data
    ):
        """Verify no route block sets wildcard CORS or conflicting security directives."""
        hosting = firebase_data.get("hosting", {})
        headers_blocks = hosting.get("headers", [])
        for block in headers_blocks:
            src = block.get("source", "")
            for h in block.get("headers", []):
                k = h.get("key", "")
                v = h.get("value", "")
                if k.lower() == "access-control-allow-origin":
                    assert v != "*", f"Wildcard CORS origin found in rule {src}"
                if k.lower() == "x-frame-options":
                    assert v == "DENY", f"Conflicting X-Frame-Options '{v}' in rule {src}"


# ==============================================================================
# Suite 2: frontend/nginx.conf Adversarial Directive Audit (Feature F15)
# ==============================================================================
class TestNginxConfAdversarialAudit:
    """Adversarial validation of frontend/nginx.conf directives and 'always;' flag."""

    @pytest.fixture(scope="class")
    def nginx_lines(self):
        conf_path = FRONTEND_DIR / "nginx.conf"
        assert conf_path.exists(), f"nginx.conf not found at {conf_path}"
        text = conf_path.read_text(encoding="utf-8")
        return [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#")]

    @pytest.fixture(scope="class")
    def add_header_directives(self, nginx_lines):
        directives = [line for line in nginx_lines if line.startswith("add_header")]
        assert len(directives) >= 6, f"Expected >= 6 add_header directives, got {len(directives)}"
        return directives

    def test_nginx_conf_all_add_header_directives_contain_always_flag(
        self, add_header_directives
    ):
        """CRITICAL: Every add_header directive must end with 'always;' so error pages do not drop headers.

        Without 'always;', Nginx strips headers on 400, 401, 403, 404, 500, 502, 503 responses,
        leaving error responses vulnerable to clickjacking, MIME sniffing, and framing.
        """
        for directive in add_header_directives:
            assert directive.endswith("always;"), (
                f"Defect: Nginx directive missing required 'always;' flag:\n  {directive}"
            )

    def test_nginx_conf_contains_all_six_security_headers(self, add_header_directives):
        """Verify CSP, nosniff, DENY, Referrer-Policy, Permissions-Policy, HSTS are defined."""
        joined = "\n".join(add_header_directives)
        required_headers = [
            "Content-Security-Policy",
            'X-Content-Type-Options "nosniff"',
            'X-Frame-Options "DENY"',
            'Referrer-Policy "strict-origin-when-cross-origin"',
            "Permissions-Policy",
            "Strict-Transport-Security",
        ]
        for rh in required_headers:
            assert rh in joined, f"nginx.conf missing required header directive for '{rh}'"

    def test_nginx_conf_hsts_directive_structure(self, add_header_directives):
        """Verify HSTS in nginx.conf has max-age >= 31536000, includeSubDomains, and preload."""
        hsts_line = next((d for d in add_header_directives if "Strict-Transport-Security" in d), None)
        assert hsts_line is not None, "Missing HSTS in nginx.conf"
        assert "max-age=31536000" in hsts_line
        assert "includeSubDomains" in hsts_line
        assert "preload" in hsts_line

    def test_nginx_conf_has_no_wildcard_access_control(self, add_header_directives):
        """Verify nginx.conf does not set Access-Control-Allow-Origin: *."""
        for d in add_header_directives:
            assert "Access-Control-Allow-Origin" not in d or "*" not in d


# ==============================================================================
# Suite 3: infra/modules/platform/main.tf Storage CORS Audit (Feature F16)
# ==============================================================================
class TestTerraformPlatformBucketCORSAdversarialAudit:
    """Adversarial validation of GCS bucket CORS origin, methods, and variables."""

    @pytest.fixture(scope="class")
    def platform_main_tf(self):
        path = PLATFORM_MODULE_DIR / "main.tf"
        assert path.exists(), f"platform/main.tf not found at {path}"
        return path.read_text(encoding="utf-8")

    @pytest.fixture(scope="class")
    def genmedia_cors_block(self, platform_main_tf):
        match = re.search(
            r'resource\s+"google_storage_bucket"\s+"genmedia"\s+\{(.*?)\n\}',
            platform_main_tf,
            re.DOTALL,
        )
        assert match, "Could not locate google_storage_bucket.genmedia resource block"
        bucket_block = match.group(1)

        cors_match = re.search(r"cors\s+\{(.*?)\}", bucket_block, re.DOTALL)
        assert cors_match, "genmedia bucket resource is missing 'cors { ... }' block"
        return cors_match.group(1)

    def test_genmedia_cors_origin_contains_no_wildcard(self, genmedia_cors_block):
        """CRITICAL: Bucket CORS origin must NOT contain wildcard '*' or '*.*'."""
        origin_match = re.search(r"origin\s*=\s*\[(.*?)\]", genmedia_cors_block)
        assert origin_match, "Could not find 'origin = [...]' in cors block"
        origin_str = origin_match.group(1).strip()
        assert "*" not in origin_str, (
            f"Vulnerability: Wildcard origin '*' found in genmedia bucket cors origin: {origin_str}"
        )
        assert '"*"' not in origin_str
        assert "'*'" not in origin_str

    def test_genmedia_cors_origin_strictly_bound_to_local_frontend_url(
        self, genmedia_cors_block
    ):
        """Bucket CORS origin must be bound strictly to [local.frontend_url]."""
        origin_match = re.search(r"origin\s*=\s*\[(.*?)\]", genmedia_cors_block)
        assert origin_match, "Could not find 'origin = [...]' in cors block"
        origin_content = origin_match.group(1).strip()
        assert origin_content == "local.frontend_url", (
            f"Expected origin = [local.frontend_url], got origin = [{origin_content}]"
        )

    def test_genmedia_cors_methods_exclude_dangerous_http_methods(
        self, genmedia_cors_block
    ):
        """Verify CORS methods permit only safe GET/HEAD/PUT/POST, strictly excluding DELETE/TRACE/CONNECT."""
        method_match = re.search(r"method\s*=\s*\[(.*?)\]", genmedia_cors_block)
        assert method_match, "Could not find 'method = [...]' in cors block"
        methods = [m.strip().strip('"').strip("'") for m in method_match.group(1).split(",")]

        # Forbidden methods
        forbidden_methods = ["*", "DELETE", "CONNECT", "TRACE", "OPTIONS"]
        for fm in forbidden_methods:
            assert fm not in methods, f"Dangerous/redundant method '{fm}' permitted in bucket CORS"

        # Required safe methods for retrieval and direct upload
        assert "GET" in methods, "CORS missing GET method"
        assert "HEAD" in methods, "CORS missing HEAD method"
        assert "PUT" in methods, "CORS missing PUT method (resumable/presigned uploads)"
        assert "POST" in methods, "CORS missing POST method (multipart uploads)"

    def test_platform_local_frontend_url_resolution(self, platform_main_tf):
        """Verify local.frontend_url falls back safely to Firebase URL and never defaults to '*'."""
        assert "local.frontend_url" in platform_main_tf
        # Check fallback logic
        assert "var.frontend_url != \"\" ? var.frontend_url :" in platform_main_tf
        assert ".web.app" in platform_main_tf

    def test_platform_variables_tf_declares_frontend_url(self):
        """Verify infra/modules/platform/variables.tf defines variable 'frontend_url'."""
        var_path = PLATFORM_MODULE_DIR / "variables.tf"
        assert var_path.exists()
        content = var_path.read_text(encoding="utf-8")
        assert 'variable "frontend_url"' in content
        assert 'type        = string' in content or 'type = string' in content

    def test_platform_backend_env_vars_includes_both_cors_origins_and_frontend_url(
        self, platform_main_tf
    ):
        """Verify backend_env_vars supplies both CORS_ORIGINS and FRONTEND_URL to prevent startup crash."""
        assert '"CORS_ORIGINS"' in platform_main_tf
        assert '"FRONTEND_URL"' in platform_main_tf
        # Confirm they reference local.frontend_url
        assert '"FRONTEND_URL"           = local.frontend_url' in platform_main_tf or \
               '"FRONTEND_URL" = local.frontend_url' in platform_main_tf


# ==============================================================================
# Suite 4: Parity & Adversarial Oracle Verification
# ==============================================================================
class TestCrossConfigParityAndOracles:
    """Differential comparison between frontend configs and oracle failure detection."""

    def test_parity_between_firebase_json_and_nginx_conf_security_headers(self):
        """Verify parity between Firebase Hosting and Nginx browser security policies."""
        firebase_json = json.loads((FRONTEND_DIR / "firebase.json").read_text(encoding="utf-8"))
        nginx_text = (FRONTEND_DIR / "nginx.conf").read_text(encoding="utf-8")

        global_block = next(b for b in firebase_json["hosting"]["headers"] if b.get("source") == "**")
        fb_headers = {h["key"]: h["value"] for h in global_block["headers"]}

        # 1. CSP parity
        assert fb_headers["Content-Security-Policy"] in nginx_text, (
            "CSP policy mismatch between firebase.json and nginx.conf"
        )

        # 2. Nosniff parity
        assert 'add_header X-Content-Type-Options "nosniff" always;' in nginx_text

        # 3. DENY parity
        assert 'add_header X-Frame-Options "DENY" always;' in nginx_text

        # 4. Referrer-Policy parity
        assert 'add_header Referrer-Policy "strict-origin-when-cross-origin" always;' in nginx_text

        # 5. Permissions-Policy parity
        assert f'add_header Permissions-Policy "{fb_headers["Permissions-Policy"]}" always;' in nginx_text

        # 6. HSTS parity
        assert f'add_header Strict-Transport-Security "{fb_headers["Strict-Transport-Security"]}" always;' in nginx_text

    def test_oracle_detects_missing_always_flag_in_nginx_directive(self):
        """Oracle test: Verify test harness correctly flags any add_header directive lacking 'always;'."""
        flawed_config = """
        server {
            listen 8080;
            add_header Content-Security-Policy "default-src 'self';" always;
            add_header X-Content-Type-Options "nosniff";
        }
        """

        def check_nginx_always(conf: str) -> list[str]:
            flaws = []
            for raw_line in conf.splitlines():
                line = raw_line.split("#")[0].strip()
                if line.startswith("add_header") and not line.endswith("always;"):
                    flaws.append(line)
            return flaws

        flaws = check_nginx_always(flawed_config)
        assert len(flaws) == 1
        assert 'add_header X-Content-Type-Options "nosniff";' in flaws[0]

        # Ensure live nginx.conf has 0 flaws
        live_conf = (FRONTEND_DIR / "nginx.conf").read_text(encoding="utf-8")
        assert len(check_nginx_always(live_conf)) == 0

    def test_oracle_detects_wildcard_cors_in_terraform_bucket(self):
        """Oracle test: Verify test harness correctly flags wildcard CORS origin in HCL."""
        vulnerable_hcl = """
        resource "google_storage_bucket" "genmedia" {
            name = "test-bucket"
            cors {
                origin = ["*"]
                method = ["GET"]
            }
        }
        """

        def check_hcl_wildcard(hcl: str) -> bool:
            cors_match = re.search(r"cors\s+\{(.*?)\}", hcl, re.DOTALL)
            if not cors_match:
                return False
            origin_match = re.search(r"origin\s*=\s*\[(.*?)\]", cors_match.group(1))
            if not origin_match:
                return False
            origins = [o.strip().strip('"').strip("'") for o in origin_match.group(1).split(",")]
            return "*" in origins

        assert check_hcl_wildcard(vulnerable_hcl) is True

        # Ensure live platform/main.tf is NOT flagged
        live_tf = (PLATFORM_MODULE_DIR / "main.tf").read_text(encoding="utf-8")
        assert check_hcl_wildcard(live_tf) is False


# ==============================================================================
# Suite 5: Terraform Validation Execution (Features F16, F19)
# ==============================================================================
class TestTerraformValidationCLI:
    """Executes live terraform validate commands against platform module and dev-infra."""

    def test_terraform_validate_platform_module_clean(self):
        """Execute 'terraform validate' on infra/modules/platform."""
        res = subprocess.run(
            ["terraform", f"-chdir={PLATFORM_MODULE_DIR}", "validate", "-no-color"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res.returncode == 0, f"Platform module terraform validate failed:\n{res.stderr}\n{res.stdout}"
        assert "The configuration is valid." in res.stdout

    def test_terraform_validate_dev_infra_clean(self):
        """Execute 'terraform validate' on infra/environments/dev-infra-example."""
        res = subprocess.run(
            ["terraform", f"-chdir={DEV_INFRA_DIR}", "validate", "-no-color"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res.returncode == 0, f"Dev-infra terraform validate failed:\n{res.stderr}\n{res.stdout}"
        assert "The configuration is valid." in res.stdout
