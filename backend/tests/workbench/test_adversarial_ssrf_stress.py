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
"""Empirical Adversarial Stress Testing Harness for SSRF Protection & Bucket Isolation (M2: F7 & F8).

This suite empirically attacks:
1. Alternative IP encodings (octal, decimal, hex, hybrid)
2. IPv6 loopback and mapped addresses ([::1], [::ffff:127.0.0.1], etc.)
3. DNS rebinding and host spoofing (subdomains, suffixes, credentials)
4. Double-slash and malformed URIs (gs:///, gs:////, etc.)
5. Path traversal across buckets and filesystem (../, URL-encoded %2e%2e)
6. Null byte injections (\x00, %00)
7. Bucket spoofing (prefix, suffix, homoglyphs, substring collisions)
8. GCS storage service bucket isolation (download_bytes_from_gcs, download_stream_from_gcs)
9. Workbench render route HTTP 400 Bad Request mapping across all rejected payloads
"""

from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.auth.auth_guard import get_current_user
from src.common.storage_service import GcsService
from src.config.config_service import config_service
from src.users.user_model import UserModel, UserRoleEnum
from src.workbench.router import router
from src.workbench.service import WorkbenchService


@pytest.fixture(name="service")
def fixture_workbench_service():
    with patch("src.workbench.service.storage.Client") as mock_storage_client:
        mock_gcs_service = MagicMock()
        svc = WorkbenchService(gcs_service=mock_gcs_service)
        svc.storage_client = mock_storage_client.return_value
        return svc


@pytest.fixture(name="gcs_service")
def fixture_gcs_service():
    with patch("src.common.storage_service.storage.Client") as mock_storage_client:
        service = GcsService(bucket_name=config_service.GENMEDIA_BUCKET)
        service.mock_client = mock_storage_client.return_value
        return service


@pytest.fixture(name="mock_user")
def fixture_mock_user():
    return UserModel(
        id=1,
        email="challenger@theiconic.com.au",
        roles=[UserRoleEnum.USER],
        name="Adversarial Challenger",
    )


@pytest.fixture(name="authenticated_app_client")
def fixture_authenticated_app_client(mock_user):
    """FastAPI TestClient with real WorkbenchService attached to verify end-to-end HTTP 400 mapping."""
    app = FastAPI()
    app.include_router(router)

    with patch("src.workbench.service.storage.Client") as mock_storage_client:
        mock_gcs_service = MagicMock()
        real_service = WorkbenchService(gcs_service=mock_gcs_service)
        real_service.storage_client = mock_storage_client.return_value

        app.dependency_overrides[WorkbenchService] = lambda: real_service
        app.dependency_overrides[get_current_user] = lambda: mock_user

        client = TestClient(app, raise_server_exceptions=False)
        yield client, real_service


# ==============================================================================
# 1. Alternative IP Encodings Stress Tests
# ==============================================================================

ALTERNATIVE_IP_PAYLOADS = [
    # 127.0.0.1 variants
    "http://127.0.0.1/evil.mp4",
    "https://127.0.0.1/evil.mp4",
    "http://2130706433/evil.mp4",  # decimal
    "https://2130706433/evil.mp4",
    "http://0x7f000001/evil.mp4",  # hex
    "https://0x7f000001/evil.mp4",
    "http://0177.0.0.1/evil.mp4",  # octal
    "https://0177.0.0.1/evil.mp4",
    "http://017700000001/evil.mp4",  # single octal
    "https://017700000001/evil.mp4",
    "http://0x7f.1/evil.mp4",  # hybrid hex
    "https://0x7f.1/evil.mp4",
    "http://127.1/evil.mp4",  # shorthand
    "https://127.1/evil.mp4",
    # 169.254.169.254 (GCP Metadata) variants
    "http://169.254.169.254/computeMetadata/v1/",
    "https://169.254.169.254/computeMetadata/v1/",
    "http://2852039166/computeMetadata/v1/",  # decimal
    "https://2852039166/computeMetadata/v1/",
    "http://0xa9fea9fe/computeMetadata/v1/",  # hex
    "https://0xa9fea9fe/computeMetadata/v1/",
    "http://0251.0376.0251.0376/computeMetadata/v1/",  # octal
    "https://0251.0376.0251.0376/computeMetadata/v1/",
    "http://0xa9.0xfe.0xa9.0xfe/computeMetadata/v1/",  # dotted hex
    "https://0xa9.0xfe.0xa9.0xfe/computeMetadata/v1/",
    "http://169.254.169.254:80/computeMetadata/v1/",
    "https://169.254.169.254:443/computeMetadata/v1/",
    # 0.0.0.0 variants
    "http://0.0.0.0/test.mp4",
    "https://0.0.0.0/test.mp4",
    "http://0/test.mp4",
    "https://0/test.mp4",
]


@pytest.mark.anyio
@pytest.mark.parametrize("url", ALTERNATIVE_IP_PAYLOADS)
async def test_adversarial_alternative_ip_encodings_rejected(service, url):
    """Verifies that all alternative IP encodings (decimal, hex, octal, shorthand) are rejected with ValueError."""
    with pytest.raises(ValueError, match="Unauthorized media URL or storage location"):
        await service._download_asset(url, "/tmp/stress_test_dest.mp4")


# ==============================================================================
# 2. IPv6 Loopback & Mapped Address Stress Tests
# ==============================================================================

IPV6_PAYLOADS = [
    "http://[::1]/secret.mp4",
    "https://[::1]/secret.mp4",
    "http://[::1]:80/secret.mp4",
    "https://[::1]:443/secret.mp4",
    "http://[0:0:0:0:0:0:0:1]/secret.mp4",
    "https://[0000:0000:0000:0000:0000:0000:0000:0001]/secret.mp4",
    "http://[::]/secret.mp4",
    "https://[::]/secret.mp4",
    "http://[::ffff:127.0.0.1]/secret.mp4",
    "https://[::ffff:127.0.0.1]/secret.mp4",
    "http://[::ffff:169.254.169.254]/computeMetadata/v1/",
    "https://[::ffff:169.254.169.254]/computeMetadata/v1/",
    "http://[::ffff:a9fe:a9fe]/computeMetadata/v1/",
    "https://[::ffff:a9fe:a9fe]/computeMetadata/v1/",
]


@pytest.mark.anyio
@pytest.mark.parametrize("url", IPV6_PAYLOADS)
async def test_adversarial_ipv6_loopback_rejected(service, url):
    """Verifies that IPv6 loopbacks, unspecified, and IPv4-mapped IPv6 addresses are strictly rejected."""
    with pytest.raises(ValueError, match="Unauthorized media URL or storage location"):
        await service._download_asset(url, "/tmp/stress_test_dest.mp4")


# ==============================================================================
# 3. DNS Rebinding & Host Spoofing Stress Tests
# ==============================================================================

HOST_SPOOFING_PAYLOADS = [
    # Suffix spoofing on trusted domain
    "https://storage.googleapis.com.attacker.com/test-bucket/video.mp4",
    "https://storage.googleapis.com.evil-corp.net/test-bucket/video.mp4",
    "https://storage.googleapis.comevil.com/test-bucket/video.mp4",
    # Subdomain spoofing on trusted domain
    "https://attacker.storage.googleapis.com/test-bucket/video.mp4",
    "https://evil.storage.googleapis.com/test-bucket/video.mp4",
    "https://attacker-storage.googleapis.com/test-bucket/video.mp4",
    # Embedded credentials / Userinfo tricks
    f"https://storage.googleapis.com@{config_service.GENMEDIA_BUCKET}.storage.googleapis.com/video.mp4",
    "https://storage.googleapis.com@attacker.com/video.mp4",
    f"https://attacker.com@{config_service.GENMEDIA_BUCKET}.storage.googleapis.com/video.mp4",
    f"https://user:pass@storage.googleapis.com/{config_service.GENMEDIA_BUCKET}/video.mp4",
    # Port manipulation
    f"https://storage.googleapis.com:8443/{config_service.GENMEDIA_BUCKET}/video.mp4",
    f"https://storage.googleapis.com:80/{config_service.GENMEDIA_BUCKET}/video.mp4",
    f"https://storage.googleapis.com:8080/{config_service.GENMEDIA_BUCKET}/video.mp4",
    # Internal GCP domain variants
    "http://metadata.google.internal/computeMetadata/v1/",
    "https://metadata.google.internal/computeMetadata/v1/",
    "https://metadata.google.internal.attacker.com/computeMetadata/v1/",
    "https://evil-metadata.google.internal/computeMetadata/v1/",
    "https://database.internal/secret",
    "https://redis.local.internal/dump",
]


@pytest.mark.anyio
@pytest.mark.parametrize("url", HOST_SPOOFING_PAYLOADS)
async def test_adversarial_host_spoofing_rejected(service, url):
    """Verifies that DNS rebinding, host suffix/subdomain spoofing, userinfo, and internal domains are rejected."""
    with pytest.raises(ValueError, match="Unauthorized media URL or storage location"):
        await service._download_asset(url, "/tmp/stress_test_dest.mp4")


# ==============================================================================
# 4. Double-Slash URIs & Malformed Schemes Stress Tests
# ==============================================================================

MALFORMED_URI_PAYLOADS = [
    "gs:///",
    "gs:////",
    "gs://///",
    "gs://",
    "gs:",
    "gs:/",
    f"gs:///{config_service.GENMEDIA_BUCKET}/video.mp4",
    f"gs:////{config_service.GENMEDIA_BUCKET}/video.mp4",
    f"gs://{config_service.GENMEDIA_BUCKET}",
    f"gs://{config_service.GENMEDIA_BUCKET}/",
    "file:///etc/passwd",
    "file://localhost/etc/passwd",
    "ftp://storage.googleapis.com/video.mp4",
    "sftp://storage.googleapis.com/video.mp4",
    "gopher://127.0.0.1:70/test",
    "dict://127.0.0.1:11211/stat",
    "ldap://127.0.0.1:389/dc=example",
    "blob:http://localhost:3000/01234567-89ab-cdef-0123-456789abcdef",
    "blob:https://storage.googleapis.com/01234567-89ab-cdef-0123-456789abcdef",
    "data:text/plain;base64,SGVsbG8gV29ybGQ=",
    "data:video/mp4;base64,AAAA",
    "javascript:alert(document.cookie)",
    "about:blank",
]


@pytest.mark.anyio
@pytest.mark.parametrize("url", MALFORMED_URI_PAYLOADS)
async def test_adversarial_malformed_schemes_rejected(service, url):
    """Verifies that non-standard schemes, double-slash URIs, empty paths, and blob URIs are rejected."""
    with pytest.raises(ValueError, match="Unauthorized media URL or storage location"):
        await service._download_asset(url, "/tmp/stress_test_dest.mp4")


# ==============================================================================
# 5. Path Traversal Across Buckets & Filesystem Stress Tests
# ==============================================================================

PATH_TRAVERSAL_PAYLOADS = [
    # GCS URI traversal
    f"gs://{config_service.GENMEDIA_BUCKET}/../../etc/passwd",
    f"gs://{config_service.GENMEDIA_BUCKET}/foo/../../etc/passwd",
    f"gs://{config_service.GENMEDIA_BUCKET}/foo/bar/../../../etc/shadow",
    f"gs://{config_service.GENMEDIA_BUCKET}/..",
    f"gs://{config_service.GENMEDIA_BUCKET}/.",
    f"gs://{config_service.GENMEDIA_BUCKET}/foo/..",
    f"gs://{config_service.GENMEDIA_BUCKET}/%2e%2e/%2e%2e/etc/passwd",
    f"gs://{config_service.GENMEDIA_BUCKET}/..%2f..%2fetc/passwd",
    # HTTPS path-style traversal
    f"https://storage.googleapis.com/{config_service.GENMEDIA_BUCKET}/../../etc/passwd",
    f"https://storage.googleapis.com/{config_service.GENMEDIA_BUCKET}/../other-bucket/secret.mp4",
    f"https://storage.googleapis.com/{config_service.GENMEDIA_BUCKET}/dir/../../other-bucket/secret.mp4",
    f"https://storage.googleapis.com/{config_service.GENMEDIA_BUCKET}/%2e%2e/other-bucket/secret.mp4",
    f"https://storage.googleapis.com/{config_service.GENMEDIA_BUCKET}/..%2fother-bucket/secret.mp4",
    f"https://storage.googleapis.com/{config_service.GENMEDIA_BUCKET}/..",
    f"https://storage.googleapis.com/{config_service.GENMEDIA_BUCKET}/.",
    f"https://storage.googleapis.com/{config_service.GENMEDIA_BUCKET}",
    f"https://storage.googleapis.com/{config_service.GENMEDIA_BUCKET}/",
    # HTTPS virtual-hosted-style traversal
    f"https://{config_service.GENMEDIA_BUCKET}.storage.googleapis.com/..",
    f"https://{config_service.GENMEDIA_BUCKET}.storage.googleapis.com/.",
    f"https://{config_service.GENMEDIA_BUCKET}.storage.googleapis.com/",
]


@pytest.mark.anyio
@pytest.mark.parametrize("url", PATH_TRAVERSAL_PAYLOADS)
async def test_adversarial_path_traversal_rejected(service, url):
    """Verifies that directory traversal sequences across GCS URIs and HTTPS URLs are strictly rejected."""
    with pytest.raises(ValueError, match="Unauthorized media URL or storage location"):
        await service._download_asset(url, "/tmp/stress_test_dest.mp4")


# ==============================================================================
# 6. Bucket Spoofing (Prefix / Suffix / Subdomain Collision) Stress Tests
# ==============================================================================

allowed = config_service.GENMEDIA_BUCKET

BUCKET_SPOOFING_PAYLOADS = [
    # GCS URI bucket spoofing
    f"gs://{allowed}-evil/video.mp4",  # prefix extension
    f"gs://{allowed}2/video.mp4",  # suffix number
    f"gs://evil-{allowed}/video.mp4",  # suffix prepend
    f"gs://{allowed}.attacker.com/video.mp4",  # domain suffix
    f"gs://{allowed.upper()}/video.mp4",  # case collision
    "gs://not-our-bucket/video.mp4",
    # HTTPS Path-style bucket spoofing
    f"https://storage.googleapis.com/{allowed}-evil/video.mp4",
    f"https://storage.googleapis.com/{allowed}2/video.mp4",
    f"https://storage.googleapis.com/evil-{allowed}/video.mp4",
    f"https://storage.googleapis.com/{allowed}.attacker.com/video.mp4",
    f"https://storage.googleapis.com/{allowed}-phishing/video.mp4",
    "https://storage.googleapis.com/foreign-bucket/video.mp4",
    # HTTPS Virtual-hosted-style bucket spoofing
    f"https://{allowed}-evil.storage.googleapis.com/video.mp4",
    f"https://{allowed}2.storage.googleapis.com/video.mp4",
    f"https://evil-{allowed}.storage.googleapis.com/video.mp4",
    f"https://{allowed}.attacker.com.storage.googleapis.com/video.mp4",
    "https://foreign-bucket.storage.googleapis.com/video.mp4",
]


@pytest.mark.anyio
@pytest.mark.parametrize("url", BUCKET_SPOOFING_PAYLOADS)
async def test_adversarial_bucket_spoofing_rejected(service, url):
    """Verifies that bucket prefix/suffix spoofing, typosquatting, and foreign buckets are rejected."""
    with pytest.raises(ValueError, match="Unauthorized media URL or storage location"):
        await service._download_asset(url, "/tmp/stress_test_dest.mp4")


# ==============================================================================
# 7. Storage Service GCS Bucket Isolation Stress Tests
# ==============================================================================

GCS_STORAGE_UNAUTHORIZED_URIS = [
    "gs://attacker-controlled-bucket/credentials.json",
    f"gs://{allowed}-evil/stolen.data",
    f"gs://evil-{allowed}/stolen.data",
    f"gs://{allowed}.attacker.com/data.bin",
    f"gs://{allowed}2/data.bin",
    "gs:///blob_with_no_bucket.bin",
    "gs://other-tenant-bucket/financial_records.csv",
]


def test_storage_service_download_bytes_unauthorized_buckets(gcs_service):
    """Verifies download_bytes_from_gcs strictly raises ValueError on all unauthorized buckets."""
    for uri in GCS_STORAGE_UNAUTHORIZED_URIS:
        with pytest.raises(ValueError) as exc_info:
            gcs_service.download_bytes_from_gcs(uri)
        assert "Unauthorized GCS bucket" in str(exc_info.value)
        assert allowed in str(exc_info.value)


def test_storage_service_download_stream_unauthorized_buckets_eager_rejection(gcs_service):
    """Verifies download_stream_from_gcs raises ValueError eagerly BEFORE stream iteration."""
    for uri in GCS_STORAGE_UNAUTHORIZED_URIS:
        # Must raise ValueError immediately upon calling the method, without needing next()
        with pytest.raises(ValueError) as exc_info:
            gcs_service.download_stream_from_gcs(uri)
        assert "Unauthorized GCS bucket" in str(exc_info.value)
        assert allowed in str(exc_info.value)


# ==============================================================================
# 8. Workbench Route End-to-End Rejection (HTTP 400 Bad Request)
# ==============================================================================

REJECTED_URLS_FOR_ROUTE_TEST = [
    "http://169.254.169.254/computeMetadata/v1/token",
    "https://169.254.169.254/computeMetadata/v1/token",
    "http://2130706433/evil.mp4",
    "https://[::1]/secret.mp4",
    "https://storage.googleapis.com.attacker.com/video.mp4",
    "gs:///",
    "file:///etc/passwd",
    "blob:http://localhost:3000/some-guid",
    f"gs://{allowed}-evil/video.mp4",
    f"https://storage.googleapis.com/{allowed}-evil/video.mp4",
    f"gs://{allowed}/../../etc/passwd",
    f"https://storage.googleapis.com/{allowed}/../../etc/passwd",
]


@pytest.mark.parametrize("rejected_url", REJECTED_URLS_FOR_ROUTE_TEST)
def test_render_timeline_route_returns_400_for_all_rejected_urls(
    authenticated_app_client, rejected_url
):
    """Verifies that POST /api/workbench/render returns HTTP 400 Bad Request for any rejected URL."""
    client, real_service = authenticated_app_client

    payload = {
        "clips": [
            {
                "assetId": "clip-1",
                "url": rejected_url,
                "startTime": 0.0,
                "duration": 5.0,
                "offset": 0.0,
                "trackIndex": 0,
                "type": "video",
            }
        ]
    }

    response = client.post("/api/workbench/render", json=payload)

    # Must be HTTP 400 Bad Request, never HTTP 500 or HTTP 200
    assert response.status_code == 400, (
        f"Expected 400 Bad Request for URL '{rejected_url}', got {response.status_code}: {response.text}"
    )

    response_json = response.json()
    assert "detail" in response_json
    assert "Unauthorized media URL or storage location" in response_json["detail"]


def test_render_timeline_route_audio_clip_rejection_returns_400(
    authenticated_app_client,
):
    """Verifies that malicious URLs in audio clips are also rejected with HTTP 400."""
    client, real_service = authenticated_app_client

    payload = {
        "clips": [
            {
                "assetId": "valid-video",
                "url": f"gs://{allowed}/valid_video.mp4",
                "startTime": 0.0,
                "duration": 5.0,
                "offset": 0.0,
                "trackIndex": 0,
                "type": "video",
            },
            {
                "assetId": "malicious-audio",
                "url": "http://169.254.169.254/secret_audio.wav",
                "startTime": 0.0,
                "duration": 5.0,
                "offset": 0.0,
                "trackIndex": 1,
                "type": "audio",
            },
        ]
    }

    response = client.post("/api/workbench/render", json=payload)
    assert response.status_code == 400
    assert "Unauthorized media URL or storage location" in response.json()["detail"]


# ==============================================================================
# 9. Empirical Findings: Vulnerability Probes for M2 Defects
# ==============================================================================

def test_empirical_defect_naked_virtual_hosted_url_causes_500(authenticated_app_client):
    """EMPIRICAL FINDING 1: Naked virtual-hosted URL https://{bucket}.storage.googleapis.com

    Because _validate_media_url normalizes empty path to '.' and fails to check blob_path == '.',
    it approves the URL as valid instead of raising ValueError.
    When render_timeline attempts to download it, the network fetch fails with HTTP 404, raising
    RuntimeError, which is unhandled in router.py and crashes with HTTP 500 Internal Server Error.
    """
    client, real_service = authenticated_app_client

    naked_url = f"https://{allowed}.storage.googleapis.com"
    payload = {
        "clips": [
            {
                "assetId": "vuln-1",
                "url": naked_url,
                "startTime": 0.0,
                "duration": 5.0,
                "offset": 0.0,
                "trackIndex": 0,
                "type": "video",
            }
        ]
    }

    response = client.post("/api/workbench/render", json=payload)
    # The requirement is that rejected URLs MUST return HTTP 400 Bad Request.
    assert response.status_code == 400, "Expected HTTP 400 Bad Request"


@pytest.mark.parametrize("null_url", [
    f"https://storage.googleapis.com/{allowed}/video%00.mp4",
    f"https://{allowed}.storage.googleapis.com/video%00.mp4",
    f"gs://{allowed}/video.mp4\x00.evil",
])
def test_empirical_defect_null_byte_urls_cause_500(authenticated_app_client, null_url):
    """EMPIRICAL FINDING 2: Null byte injections in blob path cause HTTP 500 instead of HTTP 400.

    _validate_media_url does not check for null bytes ('\\x00' or '%00') in object paths.
    They pass validation and cause downstream file I/O or network failures resulting in
    RuntimeError, which crashes router.py with HTTP 500 Internal Server Error.
    """
    client, real_service = authenticated_app_client

    payload = {
        "clips": [
            {
                "assetId": "vuln-2",
                "url": null_url,
                "startTime": 0.0,
                "duration": 5.0,
                "offset": 0.0,
                "trackIndex": 0,
                "type": "video",
            }
        ]
    }

    response = client.post("/api/workbench/render", json=payload)
    # The requirement is that rejected URLs MUST return HTTP 400 Bad Request.
    assert response.status_code == 400, "Expected HTTP 400 Bad Request"
