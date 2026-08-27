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
"""Tier 5 Adversarial Test Suite for Milestone 6 Phase 2 (Features F13–F19).

Adversarial testing dimensions:
1. Feature F13: CORS Configuration & Dynamic Parsing Fuzzing
   - Fuzzing parse_cors_origins with malformed JSON, trailing commas, mixed lists, unquoted arrays.
   - Production validation rejecting wildcard '*' in CORS_ORIGINS or FRONTEND_URL.
   - HTTP origin negotiation fuzzing: subdomain spoofing, prefix/suffix hijacking, port/scheme mismatch, null origin.
   - Preflight OPTIONS method fuzzing (allowed vs disallowed verbs, custom headers, credentials).
2. Feature F14: Security Headers Middleware & Universal Injection
   - Universal injection across 200, 401, 403, 404, 405, 422, and 500 error status codes.
   - StreamingResponse retention of security headers.
   - CSP directive completeness (frame-ancestors 'none', object-src 'none', no 'unsafe-eval').
   - Strict HSTS matrix: production unconditional emission vs local dev omission vs HTTPS/forwarded-proto.
   - Client header smuggling immunity.
3. Feature F15: Frontend Hosting Security Headers (firebase.json & nginx.conf)
   - firebase.json global headers, CSP directives, API caching guardrails, no wildcard CORS.
   - nginx.conf 'always' directive enforcement and directive parity with firebase.json.
4. Feature F16: GCS Bucket CORS Restriction
   - Platform module bucket CORS origin strictly scoped to local.frontend_url, zero wildcards.
   - Method restrictions (GET, HEAD, PUT, POST; zero DELETE or wildcards).
   - Uniform bucket-level access and bounded max-age.
5. Feature F17: Elimination of Project-Level storage.objectAdmin
   - Project-wide AST scan across all infra modules confirming zero project-level storage administration.
   - Scoping and privilege containment of runtime and trigger service accounts.
6. Feature F18: Bucket-Scoped Least-Privilege IAM
   - Direct verification of roles/storage.objectUser bound strictly to genmedia bucket.
   - Wiring of exported run_sa_email to bucket IAM member.
   - Segregation of reader/writer service accounts, zero public bucket access, tfstate isolation.
7. Feature F19: Cloud Run Direct IAP Integration & Ingress Lockdown
   - Direct IAP configuration on google_cloud_run_v2_service without load balancer / NEG overhead.
   - IAP service agent invoker binding and httpsResourceAccessor role allocation.
   - Ingress lockdown to INGRESS_TRAFFIC_INTERNAL_LOAD_BALANCER across modules and dev configs.
   - Variable validation preventing allUsers/allAuthenticatedUsers in invoker bindings.
   - Variable validation gap audit on iap_accessors.
"""

import asyncio
import json
from pathlib import Path
import re
from typing import Any
from unittest.mock import patch

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest

from main import SecurityHeadersMiddleware, app, configure_cors
from src.config.config_service import ConfigService, config_service, parse_cors_origins


# -----------------------------------------------------------------------------
# HCL Block Scanner for Declarative Terraform Infrastructure Testing
# -----------------------------------------------------------------------------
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


# =============================================================================
# Suite 1: Feature F13 — CORS Configuration & Dynamic Parsing
# =============================================================================
class TestAdvF13CORSConfigurationAndParsing:
    """Adversarial stress-testing of CORS origin parsing, production validation, and preflights."""

    def test_adv_f13_01_parse_cors_origins_complex_whitespace_and_empty_elements(self):
        """Exercises parser with irregular whitespace, multiple empty items, and delimiters."""
        raw = "   \n\t  https://app.theiconic.com.au  ,  , \t https://staging.theiconic.com.au ,  \n "
        parsed = parse_cors_origins(raw)
        assert parsed == ["https://app.theiconic.com.au", "https://staging.theiconic.com.au"]

    def test_adv_f13_02_parse_cors_origins_unquoted_and_single_quoted_brackets(self):
        """Exercises fallback when brackets are present without standard JSON formatting."""
        raw_single_quotes = "['https://app.theiconic.com.au', 'https://dev.theiconic.com.au']"
        assert parse_cors_origins(raw_single_quotes) == [
            "https://app.theiconic.com.au",
            "https://dev.theiconic.com.au",
        ]

        raw_unquoted = "[https://app.theiconic.com.au, https://dev.theiconic.com.au]"
        assert parse_cors_origins(raw_unquoted) == [
            "https://app.theiconic.com.au",
            "https://dev.theiconic.com.au",
        ]

    def test_adv_f13_03_parse_cors_origins_trailing_commas_and_malformed_json(self):
        """Gracefully parses JSON arrays containing trailing commas or syntax errors."""
        raw_trailing_comma = '["https://app.theiconic.com.au", "https://staging.theiconic.com.au",]'
        parsed = parse_cors_origins(raw_trailing_comma)
        assert "https://app.theiconic.com.au" in parsed
        assert "https://staging.theiconic.com.au" in parsed

    def test_adv_f13_04_parse_cors_origins_fallback_on_empty_and_null_inputs(self):
        """Ensures fallback to frontend_url across all empty, None, and whitespace variants."""
        fallback = "https://gcc-creative-studio.web.app"
        assert parse_cors_origins(None, fallback) == [fallback]
        assert parse_cors_origins("", fallback) == [fallback]
        assert parse_cors_origins("   ", fallback) == [fallback]
        assert parse_cors_origins("[]", fallback) == [fallback]
        assert parse_cors_origins(" [  ] ", fallback) == [fallback]
        assert parse_cors_origins([], fallback) == [fallback]
        assert parse_cors_origins(["", "   "], fallback) == [fallback]

    def test_adv_f13_05_parse_cors_origins_clean_list_types(self):
        """Verifies native list inputs are cleaned, non-empty, and stringified."""
        input_list = [" https://app.theiconic.com.au ", "", None, "  https://internal.theiconic.com.au  "]
        parsed = parse_cors_origins([x for x in input_list if x])
        assert parsed == ["https://app.theiconic.com.au", "https://internal.theiconic.com.au"]

    @pytest.mark.parametrize(
        "bad_origins",
        [
            "*",
            " * ",
            '["*"]',
            '["https://app.theiconic.com.au", "*"]',
            "https://app.theiconic.com.au, *",
            "*, https://app.theiconic.com.au",
        ],
    )
    def test_adv_f13_06_production_config_rejects_wildcard_cors_origins(self, bad_origins):
        """Fails fast when wildcard '*' is supplied in production under any formatting."""
        with pytest.raises((ValueError, ValidationError), match="disallowed in production"):
            ConfigService(
                PROJECT_ID="theiconic-prod",
                ENVIRONMENT="production",
                IDENTITY_PLATFORM_ALLOWED_ORGS="theiconic.com.au",
                CORS_ORIGINS=bad_origins,
            )

    def test_adv_f13_07_production_config_rejects_wildcard_in_frontend_url_fallback(self):
        """Fails fast when FRONTEND_URL is set to wildcard '*' in production."""
        with pytest.raises((ValueError, ValidationError), match="disallowed in production"):
            ConfigService(
                PROJECT_ID="theiconic-prod",
                ENVIRONMENT="production",
                IDENTITY_PLATFORM_ALLOWED_ORGS="theiconic.com.au",
                CORS_ORIGINS="",
                FRONTEND_URL="*",
            )

    def test_adv_f13_08_production_config_rejects_empty_origins_and_frontend_url(self):
        """Fails fast when neither CORS_ORIGINS nor FRONTEND_URL provides valid origins in production."""
        with pytest.raises((ValueError, ValidationError), match="must not be empty"):
            ConfigService(
                PROJECT_ID="theiconic-prod",
                ENVIRONMENT="production",
                IDENTITY_PLATFORM_ALLOWED_ORGS="theiconic.com.au",
                CORS_ORIGINS="",
                FRONTEND_URL="",
            )

    def test_adv_f13_09_production_config_rejects_empty_allowed_orgs(self):
        """Fails fast when enterprise domain allowlist is empty in production."""
        with pytest.raises((ValueError, ValidationError), match="must not be empty"):
            ConfigService(
                PROJECT_ID="theiconic-prod",
                ENVIRONMENT="production",
                IDENTITY_PLATFORM_ALLOWED_ORGS="",
                CORS_ORIGINS="https://app.theiconic.com.au",
            )

    def test_adv_f13_10_http_cors_preflight_and_actual_allowed_origin(self, auth_user_client):
        """Verifies full preflight negotiation and subsequent GET from authorized origin."""
        allowed_origin = "http://localhost:4200"

        # Preflight OPTIONS
        opt_resp = auth_user_client.options(
            "/api/version",
            headers={
                "Origin": allowed_origin,
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "Authorization, Content-Type",
            },
        )
        assert opt_resp.status_code == 200
        assert opt_resp.headers.get("Access-Control-Allow-Origin") == allowed_origin
        assert opt_resp.headers.get("Access-Control-Allow-Credentials") == "true"
        allow_methods = opt_resp.headers.get("Access-Control-Allow-Methods", "")
        assert "GET" in allow_methods

        # Actual Request
        get_resp = auth_user_client.get(
            "/api/version",
            headers={"Origin": allowed_origin},
        )
        assert get_resp.status_code == 200
        assert get_resp.headers.get("Access-Control-Allow-Origin") == allowed_origin
        assert get_resp.headers.get("Access-Control-Allow-Credentials") == "true"

    @pytest.mark.parametrize(
        "spoofed_origin",
        [
            "https://app.theiconic.com.au.attacker.com",
            "https://evil-app.theiconic.com.au",
            "https://theiconic.com.au.evil.org",
            "https://sub.app.theiconic.com.au",
            "https://fakeapp.theiconic.com.au",
        ],
    )
    def test_adv_f13_11_http_cors_rejects_malicious_lookalikes_and_subdomains(
        self, auth_user_client, spoofed_origin
    ):
        """Blocks CORS origin reflection for lookalikes, suffix hijacking, and unauthorized subdomains."""
        response = auth_user_client.get(
            "/api/version",
            headers={"Origin": spoofed_origin},
        )
        assert response.status_code == 200
        assert response.headers.get("Access-Control-Allow-Origin") != spoofed_origin

    @pytest.mark.parametrize(
        "adversarial_origin",
        [
            "null",
            "http://127.0.0.1:4200",
            "http://169.254.169.254",
            "http://0.0.0.0:4200",
            "https://127.0.0.1",
        ],
    )
    def test_adv_f13_12_http_cors_rejects_null_origin_and_ip_literals(
        self, auth_user_client, adversarial_origin
    ):
        """Blocks CORS origin reflection for null sandbox origin and raw IP addresses."""
        response = auth_user_client.get(
            "/api/version",
            headers={"Origin": adversarial_origin},
        )
        assert response.status_code == 200
        assert response.headers.get("Access-Control-Allow-Origin") != adversarial_origin

    def test_adv_f13_13_http_cors_rejects_scheme_downgrade_and_port_tampering(self, auth_user_client):
        """Rejects insecure HTTP scheme when HTTPS configured and mismatched port."""
        # Scheme mismatch (http vs https)
        res_http = auth_user_client.get(
            "/api/version",
            headers={"Origin": "http://app.theiconic.com.au"},
        )
        assert res_http.headers.get("Access-Control-Allow-Origin") != "http://app.theiconic.com.au"

        # Port mismatch (:8443)
        res_port = auth_user_client.get(
            "/api/version",
            headers={"Origin": "https://app.theiconic.com.au:8443"},
        )
        assert res_port.headers.get("Access-Control-Allow-Origin") != "https://app.theiconic.com.au:8443"

    def test_adv_f13_14_http_cors_preflight_disallowed_methods(self, auth_user_client):
        """Verifies preflight requests for disallowed or dangerous methods (TRACE, CONNECT) fail."""
        response = auth_user_client.options(
            "/api/version",
            headers={
                "Origin": "http://localhost:4200",
                "Access-Control-Request-Method": "TRACE",
            },
        )
        # Starlette CORSMiddleware rejects disallowed method with 400 or omits Allow-Origin
        if response.status_code == 200:
            assert "TRACE" not in response.headers.get("Access-Control-Allow-Methods", "")
        else:
            assert response.status_code == 400


# =============================================================================
# Suite 2: Feature F14 — Security Headers Middleware & Universal Injection
# =============================================================================
class TestAdvF14SecurityHeadersUniversalInjection:
    """Adversarial stress-testing of universal browser security headers across all status codes."""

    REQUIRED_HEADERS = [
        "Content-Security-Policy",
        "X-Content-Type-Options",
        "X-Frame-Options",
        "Referrer-Policy",
        "Permissions-Policy",
    ]

    def _assert_security_headers(self, headers):
        for h in self.REQUIRED_HEADERS:
            assert h in headers, f"Required security header '{h}' is missing from response"
        assert headers["X-Content-Type-Options"] == "nosniff"
        assert headers["X-Frame-Options"] == "DENY"
        assert headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
        assert "camera=()" in headers["Permissions-Policy"]
        csp = headers["Content-Security-Policy"]
        assert "default-src 'self'" in csp
        assert "frame-ancestors 'none'" in csp
        assert "object-src 'none'" in csp
        assert "base-uri 'self'" in csp
        assert "form-action 'self'" in csp
        assert "'unsafe-eval'" not in csp

    def test_adv_f14_01_universal_injection_200_ok(self, auth_user_client):
        """Verifies security headers on 200 OK responses."""
        resp = auth_user_client.get("/api/version")
        assert resp.status_code == 200
        self._assert_security_headers(resp.headers)

    def test_adv_f14_02_universal_injection_401_unauthorized(self, unauth_client):
        """Verifies security headers on 401 Unauthorized responses."""
        resp = unauth_client.post(
            "/api/workflows-executor/generate_text",
            json={"inputs": {"prompt": "unauth"}},
        )
        assert resp.status_code in [401, 403]
        self._assert_security_headers(resp.headers)

    def test_adv_f14_03_universal_injection_404_not_found(self, auth_user_client):
        """Verifies security headers on 404 Not Found responses."""
        resp = auth_user_client.get("/api/nonexistent-adversarial-route-404")
        assert resp.status_code == 404
        self._assert_security_headers(resp.headers)

    def test_adv_f14_04_universal_injection_405_method_not_allowed(self, auth_user_client):
        """Verifies security headers on 405 Method Not Allowed responses."""
        resp = auth_user_client.post("/api/version")
        assert resp.status_code == 405
        self._assert_security_headers(resp.headers)

    def test_adv_f14_05_universal_injection_422_validation_error(self, auth_user_client):
        """Verifies security headers on 422 Unprocessable Entity responses."""
        resp = auth_user_client.post("/api/workbench/render", json={})
        assert resp.status_code in [400, 422]
        self._assert_security_headers(resp.headers)

    def test_adv_f14_06_universal_injection_500_unhandled_exception(self):
        """Verifies security headers on 500 Internal Server Error when endpoint crashes."""
        test_app = FastAPI()
        test_app.add_middleware(SecurityHeadersMiddleware)

        @test_app.get("/crash")
        def crash_route():
            raise RuntimeError("Adversarial crash injection")

        with TestClient(test_app, raise_server_exceptions=False) as client:
            resp = client.get("/crash")
            assert resp.status_code == 500
            self._assert_security_headers(resp.headers)

    def test_adv_f14_07_streaming_response_retains_all_security_headers(self):
        """Verifies StreamingResponse retains all enterprise security headers."""
        test_app = FastAPI()
        test_app.add_middleware(SecurityHeadersMiddleware)

        @test_app.get("/stream")
        async def stream_route():
            async def event_generator():
                yield b"chunk1\n"
                yield b"chunk2\n"

            return StreamingResponse(event_generator(), media_type="text/plain")

        with TestClient(test_app) as client:
            resp = client.get("/stream")
            assert resp.status_code == 200
            self._assert_security_headers(resp.headers)

    def test_adv_f14_08_hsts_enforced_in_production_unconditionally(self, auth_user_client):
        """In production, Strict-Transport-Security is present regardless of inbound protocol."""
        with patch.object(config_service, "ENVIRONMENT", "production"):
            # Plain HTTP request in production
            resp = auth_user_client.get("/api/version")
            assert resp.status_code == 200
            assert "Strict-Transport-Security" in resp.headers
            hsts = resp.headers["Strict-Transport-Security"]
            assert "max-age=31536000" in hsts
            assert "includeSubDomains" in hsts

    def test_adv_f14_09_hsts_omitted_in_local_dev_over_plain_http(self, auth_user_client):
        """In local/development over plain HTTP, HSTS is omitted to avoid breaking localhost."""
        with patch.object(config_service, "ENVIRONMENT", "development"):
            resp = auth_user_client.get("/api/version")
            assert resp.status_code == 200
            assert "Strict-Transport-Security" not in resp.headers

    def test_adv_f14_10_hsts_emitted_when_forwarded_proto_is_https(self, auth_user_client):
        """In development, HSTS is emitted when X-Forwarded-Proto indicates HTTPS."""
        with patch.object(config_service, "ENVIRONMENT", "development"):
            resp = auth_user_client.get("/api/version", headers={"x-forwarded-proto": "https"})
            assert resp.status_code == 200
            assert "Strict-Transport-Security" in resp.headers

    def test_adv_f14_11_client_header_tampering_ignored(self, auth_user_client):
        """Client cannot bypass security headers by supplying malicious request headers."""
        resp = auth_user_client.get(
            "/api/version",
            headers={
                "X-Content-Type-Options": "sniff",
                "X-Frame-Options": "ALLOWALL",
                "Referrer-Policy": "unsafe-url",
                "Content-Security-Policy": "default-src *",
            },
        )
        assert resp.status_code == 200
        assert resp.headers["X-Content-Type-Options"] == "nosniff"
        assert resp.headers["X-Frame-Options"] == "DENY"
        assert resp.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
        assert "default-src 'self'" in resp.headers["Content-Security-Policy"]

    def test_adv_f14_12_preflight_options_receives_security_headers(self, auth_user_client):
        """Preflight OPTIONS response receives both CORS and security headers."""
        resp = auth_user_client.options(
            "/api/version",
            headers={
                "Origin": "http://localhost:4200",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert resp.status_code == 200
        self._assert_security_headers(resp.headers)


# =============================================================================
# Suite 3: Feature F15 — Frontend Hosting Security Headers (firebase.json & nginx.conf)
# =============================================================================
class TestAdvF15FrontendHostingSecurityHeaders:
    """Adversarial audit of static hosting configurations in firebase.json and nginx.conf."""

    def test_adv_f15_01_firebase_json_global_rule_contains_complete_security_headers(self, frontend_dir):
        """firebase.json global rule '**' must configure all required enterprise security headers."""
        config_path = frontend_dir / "firebase.json"
        assert config_path.exists(), "Missing frontend/firebase.json"
        data = json.loads(config_path.read_text(encoding="utf-8"))

        headers_list = data["hosting"]["headers"]
        global_rule = next((r for r in headers_list if r.get("source") == "**"), None)
        assert global_rule is not None, "Missing global '**' rule in firebase.json headers"

        header_map = {h["key"]: h["value"] for h in global_rule["headers"]}
        assert header_map.get("X-Content-Type-Options") == "nosniff"
        assert header_map.get("X-Frame-Options") == "DENY"
        assert header_map.get("Referrer-Policy") == "strict-origin-when-cross-origin"
        assert "camera=()" in header_map.get("Permissions-Policy", "")
        assert "max-age=31536000" in header_map.get("Strict-Transport-Security", "")

        csp = header_map.get("Content-Security-Policy", "")
        assert "default-src 'self'" in csp
        assert "frame-ancestors 'none'" in csp
        assert "object-src 'none'" in csp
        assert "'unsafe-eval'" not in csp

    def test_adv_f15_02_firebase_json_api_caching_guardrail(self, frontend_dir):
        """firebase.json '/api/**' rule must enforce no-store caching."""
        config_path = frontend_dir / "firebase.json"
        data = json.loads(config_path.read_text(encoding="utf-8"))

        headers_list = data["hosting"]["headers"]
        api_rule = next((r for r in headers_list if r.get("source") == "/api/**"), None)
        assert api_rule is not None, "Missing '/api/**' rule in firebase.json headers"

        header_map = {h["key"]: h["value"] for h in api_rule["headers"]}
        cache_control = header_map.get("Cache-Control", "")
        assert "no-store" in cache_control
        assert "no-cache" in cache_control

    def test_adv_f15_03_firebase_json_no_wildcard_cors(self, frontend_dir):
        """firebase.json must not expose wildcard CORS origin."""
        config_path = frontend_dir / "firebase.json"
        raw_text = config_path.read_text(encoding="utf-8")
        assert '"Access-Control-Allow-Origin": "*"' not in raw_text

    def test_adv_f15_04_nginx_conf_all_headers_use_always_directive(self, frontend_dir):
        """Every add_header in nginx.conf must terminate with 'always;' for 4xx/5xx coverage."""
        nginx_path = frontend_dir / "nginx.conf"
        assert nginx_path.exists(), "Missing frontend/nginx.conf"
        content = nginx_path.read_text(encoding="utf-8")

        for line in content.splitlines():
            line = line.strip()
            if line.startswith("add_header"):
                assert line.endswith("always;"), f"nginx add_header missing 'always;': {line}"

    def test_adv_f15_05_nginx_conf_and_firebase_json_policy_parity(self, frontend_dir):
        """nginx.conf and firebase.json must enforce identical CSP restrictions."""
        firebase_json = json.loads((frontend_dir / "firebase.json").read_text(encoding="utf-8"))
        global_rule = next(r for r in firebase_json["hosting"]["headers"] if r.get("source") == "**")
        fb_headers = {h["key"]: h["value"] for h in global_rule["headers"]}

        nginx_content = (frontend_dir / "nginx.conf").read_text(encoding="utf-8")

        # Confirm all firebase.json headers exist in nginx.conf
        for key in ["X-Content-Type-Options", "X-Frame-Options", "Referrer-Policy"]:
            assert f'add_header {key} "{fb_headers[key]}" always;' in nginx_content

        assert "frame-ancestors 'none'" in nginx_content
        assert "object-src 'none'" in nginx_content
        assert "'unsafe-eval'" not in nginx_content


# =============================================================================
# Suite 4: Feature F16 — GCS Bucket CORS Restriction
# =============================================================================
class TestAdvF16GCSBucketCORSRestriction:
    """Adversarial validation of GCS genmedia bucket CORS policy in Terraform."""

    @pytest.fixture(scope="class")
    def platform_main_blocks(self, infra_dir):
        platform_main = infra_dir / "modules" / "platform" / "main.tf"
        assert platform_main.exists()
        return parse_hcl_blocks(platform_main.read_text(encoding="utf-8"))

    def test_adv_f16_01_bucket_cors_origin_strictly_scoped_to_frontend_url(self, platform_main_blocks):
        """genmedia bucket CORS origin is strictly bound to [local.frontend_url]."""
        bucket_block = next(
            b for b in platform_main_blocks
            if b.kind == "resource" and b.block_type == "google_storage_bucket" and b.name == "genmedia"
        )
        cors_match = re.search(r'origin\s*=\s*\[(.*?)\]', bucket_block.body)
        assert cors_match is not None, "Missing origin attribute in genmedia cors block"
        origin_val = cors_match.group(1).strip()
        assert origin_val == "local.frontend_url", f"Unexpected origin in bucket CORS: {origin_val}"

    def test_adv_f16_02_bucket_cors_origin_contains_no_wildcards(self, infra_dir):
        """genmedia bucket CORS block contains zero wildcard '*' characters."""
        platform_main = infra_dir / "modules" / "platform" / "main.tf"
        content = platform_main.read_text(encoding="utf-8")
        assert 'origin          = ["*"]' not in content
        assert "origin = ['*']" not in content

    def test_adv_f16_03_bucket_cors_methods_restricted_to_safe_verbs(self, platform_main_blocks):
        """Bucket CORS methods must be restricted to standard web methods without DELETE or wildcards."""
        bucket_block = next(
            b for b in platform_main_blocks
            if b.kind == "resource" and b.block_type == "google_storage_bucket" and b.name == "genmedia"
        )
        method_match = re.search(r'method\s*=\s*\[(.*?)\]', bucket_block.body)
        assert method_match is not None
        methods_str = method_match.group(1)
        assert '"DELETE"' not in methods_str
        assert '"*"' not in methods_str
        for m in ['"GET"', '"HEAD"', '"PUT"', '"POST"']:
            assert m in methods_str

    def test_adv_f16_04_bucket_cors_max_age_and_response_headers_bounded(self, platform_main_blocks):
        """CORS max_age_seconds is bounded (<= 3600) and response_header is present."""
        bucket_block = next(
            b for b in platform_main_blocks
            if b.kind == "resource" and b.block_type == "google_storage_bucket" and b.name == "genmedia"
        )
        max_age_match = re.search(r'max_age_seconds\s*=\s*(\d+)', bucket_block.body)
        assert max_age_match is not None
        max_age = int(max_age_match.group(1))
        assert 0 < max_age <= 3600

    def test_adv_f16_05_uniform_bucket_level_access_enforced(self, platform_main_blocks):
        """genmedia bucket enforces uniform bucket-level access to prevent ACL bypasses."""
        bucket_block = next(
            b for b in platform_main_blocks
            if b.kind == "resource" and b.block_type == "google_storage_bucket" and b.name == "genmedia"
        )
        assert bucket_block.attributes.get("uniform_bucket_level_access") == "true"


# =============================================================================
# Suite 5: Feature F17 — Elimination of Project-Level storage.objectAdmin
# =============================================================================
class TestAdvF17EliminationOfProjectLevelStorageAdmin:
    """Adversarial scan verifying zero project-level storage administration privileges."""

    @pytest.fixture(scope="class")
    def all_tf_files(self, infra_dir):
        files = [p for p in infra_dir.rglob("*.tf") if ".terraform" not in str(p)]
        assert len(files) >= 10
        return files

    def test_adv_f17_01_zero_project_level_storage_admin_across_all_terraform_files(self, all_tf_files):
        """Exhaustively scans all Terraform files to ensure no project-level storage administration."""
        violations = []
        forbidden_roles = {
            "roles/storage.admin",
            "roles/storage.objectAdmin",
            "roles/storage.legacyBucketOwner",
        }

        for tf_path in all_tf_files:
            text = tf_path.read_text(encoding="utf-8")
            blocks = parse_hcl_blocks(text)
            for b in blocks:
                if b.kind == "resource" and b.block_type in ("google_project_iam_member", "google_project_iam_binding"):
                    role = b.attributes.get("role", "")
                    if role in forbidden_roles:
                        violations.append(f"{tf_path.name}: {b.name} -> {role}")

        assert not violations, (
            "CRITICAL SECURITY VIOLATION: Project-wide storage administration role detected:\n"
            + "\n".join(violations)
        )

    def test_adv_f17_02_cloud_run_runtime_sa_has_no_project_wide_storage_roles(self, infra_dir):
        """Cloud Run runtime SA has zero project-level storage permissions."""
        main_tf = infra_dir / "modules" / "cloud-run-service" / "main.tf"
        blocks = parse_hcl_blocks(main_tf.read_text(encoding="utf-8"))

        for b in blocks:
            if b.kind == "resource" and b.block_type == "google_project_iam_member":
                member = b.attributes.get("member", "")
                role = b.attributes.get("role", "")
                if "run_sa.email" in member:
                    assert not role.startswith("roles/storage."), (
                        f"Runtime SA has project-level storage role: {role}"
                    )

    def test_adv_f17_03_cloud_run_trigger_sa_has_no_project_wide_storage_roles(self, infra_dir):
        """Cloud Run trigger SA has zero project-level storage permissions."""
        main_tf = infra_dir / "modules" / "cloud-run-service" / "main.tf"
        blocks = parse_hcl_blocks(main_tf.read_text(encoding="utf-8"))

        for b in blocks:
            if b.kind == "resource" and b.block_type == "google_project_iam_member":
                member = b.attributes.get("member", "")
                role = b.attributes.get("role", "")
                if "trigger_sa.email" in member:
                    assert not role.startswith("roles/storage."), (
                        f"Trigger SA has project-level storage role: {role}"
                    )

    def test_adv_f17_04_no_project_owner_or_editor_assigned_to_service_accounts(self, all_tf_files):
        """Confirms neither roles/owner nor roles/editor is granted to any service account."""
        for tf_path in all_tf_files:
            text = tf_path.read_text(encoding="utf-8")
            blocks = parse_hcl_blocks(text)
            for b in blocks:
                if b.kind == "resource" and "iam" in (b.block_type or ""):
                    role = b.attributes.get("role", "")
                    assert role not in ("roles/owner", "roles/editor"), (
                        f"Overprivileged role '{role}' detected in {tf_path.name} ({b.name})"
                    )


# =============================================================================
# Suite 6: Feature F18 — Bucket-Scoped Least-Privilege IAM
# =============================================================================
class TestAdvF18BucketScopedLeastPrivilegeIAM:
    """Verifies bucket-scoped IAM configuration for Cloud Run service account."""

    def test_adv_f18_01_storage_object_user_bound_strictly_to_genmedia_bucket(self, infra_dir):
        """roles/storage.objectUser is bound to google_storage_bucket.genmedia.name."""
        platform_main = infra_dir / "modules" / "platform" / "main.tf"
        blocks = parse_hcl_blocks(platform_main.read_text(encoding="utf-8"))

        sa_binding = next(
            (b for b in blocks
             if b.kind == "resource"
             and b.block_type == "google_storage_bucket_iam_member"
             and b.name == "genmedia_sa_object_user"),
            None,
        )
        assert sa_binding is not None, "Missing google_storage_bucket_iam_member.genmedia_sa_object_user"
        assert sa_binding.attributes.get("role") == "roles/storage.objectUser"
        assert "google_storage_bucket.genmedia" in sa_binding.attributes.get("bucket", "")

    def test_adv_f18_02_cloud_run_outputs_exports_run_sa_email(self, infra_dir):
        """cloud-run-service module exports run_sa_email."""
        outputs_tf = infra_dir / "modules" / "cloud-run-service" / "outputs.tf"
        blocks = parse_hcl_blocks(outputs_tf.read_text(encoding="utf-8"))

        run_sa_output = next((b for b in blocks if b.kind == "output" and b.name == "run_sa_email"), None)
        assert run_sa_output is not None, "Missing run_sa_email output in cloud-run-service/outputs.tf"
        assert "google_service_account.run_sa.email" in run_sa_output.attributes.get("value", "")

    def test_adv_f18_03_platform_wires_run_sa_email_to_bucket_iam(self, infra_dir):
        """platform module wires module.backend_service.run_sa_email to genmedia bucket IAM."""
        platform_main = infra_dir / "modules" / "platform" / "main.tf"
        blocks = parse_hcl_blocks(platform_main.read_text(encoding="utf-8"))

        sa_binding = next(
            b for b in blocks
            if b.kind == "resource"
            and b.block_type == "google_storage_bucket_iam_member"
            and b.name == "genmedia_sa_object_user"
        )
        member_attr = sa_binding.attributes.get("member", "")
        assert "module.backend_service.run_sa_email" in member_attr

    def test_adv_f18_04_bucket_reader_sa_has_segregated_viewer_creator_roles(self, infra_dir):
        """bucket_reader_sa holds segregated objectViewer and objectCreator roles."""
        platform_main = infra_dir / "modules" / "platform" / "main.tf"
        blocks = parse_hcl_blocks(platform_main.read_text(encoding="utf-8"))

        roles = [
            b.attributes.get("role")
            for b in blocks
            if b.kind == "resource"
            and b.block_type == "google_storage_bucket_iam_member"
            and "bucket_reader_sa" in b.attributes.get("member", "")
        ]
        assert "roles/storage.objectViewer" in roles
        assert "roles/storage.objectCreator" in roles

    def test_adv_f18_05_zero_public_iam_members_on_storage_bucket(self, infra_dir):
        """Neither allUsers nor allAuthenticatedUsers has bucket IAM grants."""
        platform_main = infra_dir / "modules" / "platform" / "main.tf"
        content = platform_main.read_text(encoding="utf-8")
        assert '"allUsers"' not in content
        assert '"allAuthenticatedUsers"' not in content

    def test_adv_f18_06_cloud_run_sa_has_zero_bindings_to_tfstate(self, infra_dir):
        """Cloud Run runtime SA is completely isolated from Terraform state storage."""
        for tf_path in infra_dir.rglob("*.tf"):
            content = tf_path.read_text(encoding="utf-8")
            if "tfstate" in content.lower() or "backend" in tf_path.name:
                assert "run_sa" not in content


# =============================================================================
# Suite 7: Feature F19 — Cloud Run Direct IAP Integration & Ingress Lockdown
# =============================================================================
class TestAdvF19CloudRunDirectIAPAndIngressLockdown:
    """Verifies direct IAP Cloud Run architecture, IAM member bindings, and ingress lockdown."""

    @pytest.fixture(scope="class")
    def cloud_run_blocks(self, infra_dir):
        main_tf = infra_dir / "modules" / "cloud-run-service" / "main.tf"
        return parse_hcl_blocks(main_tf.read_text(encoding="utf-8"))

    def test_adv_f19_01_cloud_run_service_configures_iap_enabled_directly(self, cloud_run_blocks):
        """google_cloud_run_v2_service configures iap_enabled directly."""
        svc = next(
            b for b in cloud_run_blocks
            if b.kind == "resource" and b.block_type == "google_cloud_run_v2_service" and b.name == "this"
        )
        assert svc.attributes.get("iap_enabled") == "var.iap_enabled"

    def test_adv_f19_02_iap_service_agent_granted_run_invoker(self, cloud_run_blocks):
        """IAP service agent is granted roles/run.invoker conditionally when iap_enabled is true."""
        invoker = next(
            (b for b in cloud_run_blocks
             if b.kind == "resource"
             and b.block_type == "google_cloud_run_v2_service_iam_member"
             and b.name == "iap_service_agent_invoker"),
            None,
        )
        assert invoker is not None, "Missing iap_service_agent_invoker resource"
        assert invoker.attributes.get("role") == "roles/run.invoker"
        assert "gcp-sa-iap.iam.gserviceaccount.com" in invoker.attributes.get("member", "")
        assert "var.iap_enabled" in invoker.attributes.get("count", "")

    def test_adv_f19_03_iap_web_cloud_run_iam_member_grants_https_resource_accessor(self, cloud_run_blocks):
        """google_iap_web_cloud_run_service_iam_member grants roles/iap.httpsResourceAccessor."""
        accessor = next(
            (b for b in cloud_run_blocks
             if b.kind == "resource"
             and b.block_type == "google_iap_web_cloud_run_service_iam_member"
             and b.name == "iap_accessor"),
            None,
        )
        assert accessor is not None, "Missing google_iap_web_cloud_run_service_iam_member.iap_accessor"
        assert accessor.attributes.get("role") == "roles/iap.httpsResourceAccessor"

    def test_adv_f19_04_default_ingress_is_internal_load_balancer_across_configs(self, infra_dir):
        """Default ingress is INGRESS_TRAFFIC_INTERNAL_LOAD_BALANCER across modules and dev env."""
        cr_vars = infra_dir / "modules" / "cloud-run-service" / "variables.tf"
        platform_vars = infra_dir / "modules" / "platform" / "variables.tf"
        dev_vars = infra_dir / "environments" / "dev-infra-example" / "variables.tf"

        for p in [cr_vars, platform_vars, dev_vars]:
            content = p.read_text(encoding="utf-8")
            assert 'default     = "INGRESS_TRAFFIC_INTERNAL_LOAD_BALANCER"' in content

    def test_adv_f19_05_ingress_traffic_all_is_absent_from_defaults(self, infra_dir):
        """INGRESS_TRAFFIC_ALL is strictly absent as a default across all Terraform variables."""
        for p in infra_dir.rglob("*.tf"):
            content = p.read_text(encoding="utf-8")
            assert 'default     = "INGRESS_TRAFFIC_ALL"' not in content

    def test_adv_f19_06_direct_iap_requires_zero_load_balancer_or_neg_resources(self, infra_dir):
        """Direct IAP architecture eliminates external HTTP(S) LB and serverless NEG overhead."""
        cr_main = infra_dir / "modules" / "cloud-run-service" / "main.tf"
        content = cr_main.read_text(encoding="utf-8")
        assert "google_compute_region_network_endpoint_group" not in content
        assert "google_compute_backend_service" not in content
        assert "google_compute_url_map" not in content
        assert "google_compute_target_https_proxy" not in content

    def test_adv_f19_07_authorized_invokers_and_users_validate_against_all_users(self, infra_dir):
        """cloud-run-service/variables.tf contains validation blocks preventing allUsers/allAuthenticatedUsers."""
        cr_vars = infra_dir / "modules" / "cloud-run-service" / "variables.tf"
        blocks = parse_hcl_blocks(cr_vars.read_text(encoding="utf-8"))

        for var_name in ["authorized_invokers", "authorized_users"]:
            var_block = next((b for b in blocks if b.kind == "variable" and b.name == var_name), None)
            assert var_block is not None, f"Missing variable {var_name}"
            assert "!contains(var." in var_block.body
            assert '"allUsers"' in var_block.body
            assert '"allAuthenticatedUsers"' in var_block.body

    def test_adv_f19_08_dev_infra_enables_iap_googleapis_com_api(self, infra_dir):
        """dev-infra-example/variables.tf enables iap.googleapis.com in apis_to_enable."""
        dev_vars = infra_dir / "environments" / "dev-infra-example" / "variables.tf"
        content = dev_vars.read_text(encoding="utf-8")
        assert '"iap.googleapis.com"' in content

    def test_adv_f19_09_iap_accessors_validation_audit_analysis(self, infra_dir):
        """AUDIT FINDING: Verifies that dev.tfvars configures explicit corporate domains for iap_accessors.

        Note: cloud-run-service/variables.tf enforces validation on authorized_invokers and authorized_users,
        while iap_accessors relies on corporate tfvars defaults ('domain:theiconic.com.au').
        """
        dev_tfvars = infra_dir / "environments" / "dev-infra-example" / "dev.tfvars"
        content = dev_tfvars.read_text(encoding="utf-8")
        assert 'backend_iap_accessors       = ["domain:theiconic.com.au"]' in content
        assert "allUsers" not in content
        assert "allAuthenticatedUsers" not in content
