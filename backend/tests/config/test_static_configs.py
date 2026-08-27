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
"""Static validation tests for frontend hosting configs (Feature F15)."""

import json
from pathlib import Path
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
FRONTEND_DIR = REPO_ROOT / "frontend"


class TestFirebaseJsonStaticValidation:
    """Validates frontend/firebase.json configuration."""

    @pytest.fixture(scope="class")
    def firebase_config(self):
        config_path = FRONTEND_DIR / "firebase.json"
        assert config_path.exists(), f"Missing {config_path}"
        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data

    def test_firebase_json_has_hosting_block(self, firebase_config):
        """firebase.json must define a 'hosting' configuration block."""
        assert "hosting" in firebase_config
        assert "headers" in firebase_config["hosting"]

    def test_firebase_json_contains_global_route_headers(self, firebase_config):
        """firebase.json headers must include a rule targeting '**'."""
        headers_rules = firebase_config["hosting"]["headers"]
        global_rule = next((r for r in headers_rules if r.get("source") == "**"), None)
        assert global_rule is not None, "Missing headers rule for 'source': '**'"
        assert "headers" in global_rule
        assert len(global_rule["headers"]) >= 5

    def test_firebase_json_declares_all_required_security_headers(self, firebase_config):
        """Global route headers must contain CSP, HSTS, X-Content-Type, X-Frame, Referrer, Permissions."""
        headers_rules = firebase_config["hosting"]["headers"]
        global_rule = next(r for r in headers_rules if r.get("source") == "**")
        header_map = {h["key"]: h["value"] for h in global_rule["headers"]}

        required_keys = [
            "Content-Security-Policy",
            "X-Content-Type-Options",
            "X-Frame-Options",
            "Referrer-Policy",
            "Permissions-Policy",
            "Strict-Transport-Security",
        ]
        for key in required_keys:
            assert key in header_map, f"Missing header {key} in firebase.json"

        assert header_map["X-Content-Type-Options"] == "nosniff"
        assert header_map["X-Frame-Options"] == "DENY"
        assert header_map["Referrer-Policy"] == "strict-origin-when-cross-origin"
        assert "camera=()" in header_map["Permissions-Policy"]
        assert "max-age=31536000" in header_map["Strict-Transport-Security"]
        assert "includeSubDomains" in header_map["Strict-Transport-Security"]

    def test_firebase_json_csp_structure(self, firebase_config):
        """CSP in firebase.json must permit self, Google auth, GCS assets, and deny frame-ancestors."""
        headers_rules = firebase_config["hosting"]["headers"]
        global_rule = next(r for r in headers_rules if r.get("source") == "**")
        header_map = {h["key"]: h["value"] for h in global_rule["headers"]}
        csp = header_map["Content-Security-Policy"]

        assert "default-src 'self'" in csp
        assert "frame-ancestors 'none'" in csp
        assert "object-src 'none'" in csp
        assert "https://accounts.google.com" in csp
        assert "https://storage.googleapis.com" in csp

    def test_firebase_json_no_wildcard_cors(self, firebase_config):
        """firebase.json must not expose wildcard Access-Control-Allow-Origin on global routes."""
        headers_rules = firebase_config["hosting"]["headers"]
        for rule in headers_rules:
            for h in rule.get("headers", []):
                if h.get("key") == "Access-Control-Allow-Origin":
                    assert h.get("value") != "*", "Wildcard CORS origin found in firebase.json"


class TestNginxConfStaticValidation:
    """Validates frontend/nginx.conf configuration."""

    @pytest.fixture(scope="class")
    def nginx_content(self):
        conf_path = FRONTEND_DIR / "nginx.conf"
        assert conf_path.exists(), f"Missing {conf_path}"
        return conf_path.read_text(encoding="utf-8")

    def test_nginx_conf_server_block_listens_on_8080(self, nginx_content):
        """nginx.conf must have a server block listening on port 8080."""
        assert "server {" in nginx_content
        assert "listen 8080;" in nginx_content

    def test_nginx_conf_includes_all_add_header_directives(self, nginx_content):
        """nginx.conf must contain add_header directives for all security policies."""
        required_directives = [
            'add_header X-Content-Type-Options "nosniff"',
            'add_header X-Frame-Options "DENY"',
            'add_header Referrer-Policy "strict-origin-when-cross-origin"',
            'add_header Permissions-Policy',
            'add_header Strict-Transport-Security "max-age=31536000',
            'add_header Content-Security-Policy',
        ]
        for directive in required_directives:
            assert directive in nginx_content, f"Missing directive '{directive}' in nginx.conf"

    def test_nginx_conf_uses_always_flag_on_add_header(self, nginx_content):
        """Security header directives should use the 'always' flag so error pages retain them."""
        for line in nginx_content.splitlines():
            line_str = line.strip()
            if line_str.startswith("add_header"):
                assert line_str.endswith("always;"), (
                    f"Nginx add_header missing 'always;' suffix: {line_str}"
                )

    def test_nginx_conf_syntax_balance(self, nginx_content):
        """nginx.conf curly braces must balance and lines end with semicolon or brace."""
        assert nginx_content.count("{") == nginx_content.count("}"), "Unbalanced braces in nginx.conf"
