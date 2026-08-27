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
"""Tests for Workbench Service."""

import os
import shutil
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.config.config_service import config_service
from src.workbench.schemas import Clip, TimelineRequest
from src.workbench.service import WorkbenchService


@pytest.fixture(name="service")
def fixture_service():
    # Patch storage.Client to avoid DefaultCredentialsError during __init__
    with patch("src.workbench.service.storage.Client") as mock_storage_client:
        mock_gcs_service = AsyncMock()
        service = WorkbenchService(gcs_service=mock_gcs_service)
        service.mock_gcs_service = mock_gcs_service
        service.mock_storage_client = mock_storage_client
        return service


@pytest.mark.anyio
async def test_render_timeline_success_video_only(service):
    # 1. Setup TimelineRequest with 1 video clip using authorized GENMEDIA_BUCKET
    clip = Clip(
        assetId="1",
        url=f"gs://{config_service.GENMEDIA_BUCKET}/video.mp4",
        startTime=0.0,
        duration=5.0,
        offset=0.0,
        trackIndex=0,
        type="video",
    )
    request = TimelineRequest(clips=[clip])

    # 2. Mock GCS storage client download
    mock_bucket = MagicMock()
    mock_blob = MagicMock()
    service.storage_client.bucket.return_value = mock_bucket
    mock_bucket.blob.return_value = mock_blob

    # 3. Patch subprocess.run for ffprobe and ffmpeg
    with patch("src.workbench.service.subprocess.run") as mock_run:
        mock_process_ffprobe = MagicMock(
            returncode=0,
            stdout=b'{"streams": [{"codec_type": "video"}, {"codec_type": "audio"}]}',
        )
        mock_process_ffmpeg = MagicMock(returncode=0, stdout=b"", stderr=b"")
        mock_run.side_effect = [mock_process_ffprobe, mock_process_ffmpeg]

        output_path, temp_dir = await service.render_timeline(request)

        assert output_path.endswith("output.mp4")
        assert os.path.exists(temp_dir)

        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)

        service.storage_client.bucket.assert_called_with(config_service.GENMEDIA_BUCKET)
        mock_blob.download_to_filename.assert_called_once()
        assert mock_run.call_count == 2


@pytest.mark.anyio
async def test_render_timeline_with_audio_gaps(service):
    video_clip = Clip(
        assetId="1",
        url=f"gs://{config_service.GENMEDIA_BUCKET}/video.mp4",
        startTime=0.0,
        duration=5.0,
        offset=0.0,
        trackIndex=0,
        type="video",
    )
    audio_clip = Clip(
        assetId="2",
        url=f"gs://{config_service.GENMEDIA_BUCKET}/audio.mp3",
        startTime=2.0,
        duration=3.0,
        offset=0.0,
        trackIndex=1,
        type="audio",
    )
    request = TimelineRequest(clips=[video_clip, audio_clip])

    mock_bucket = MagicMock()
    mock_blob = MagicMock()
    service.storage_client.bucket.return_value = mock_bucket
    mock_bucket.blob.return_value = mock_blob

    with patch("src.workbench.service.subprocess.run") as mock_run:
        mock_ff_video = MagicMock(
            returncode=0,
            stdout=b'{"streams": [{"codec_type": "video"}, {"codec_type": "audio"}]}',
        )
        mock_ff_audio = MagicMock(
            returncode=0,
            stdout=b'{"streams": [{"codec_type": "audio"}]}',
        )
        mock_process_ffmpeg = MagicMock(returncode=0, stdout=b"", stderr=b"")
        mock_run.side_effect = [mock_ff_video, mock_ff_audio, mock_process_ffmpeg]

        output_path, temp_dir = await service.render_timeline(request)

        assert output_path.endswith("output.mp4")
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)

        assert mock_run.call_count == 3
        assert mock_blob.download_to_filename.call_count == 2


@pytest.mark.anyio
async def test_render_timeline_no_clips(service):
    request = TimelineRequest.model_construct(clips=[])
    with pytest.raises(ValueError, match="No clips provided"):
        await service.render_timeline(request)


@pytest.mark.anyio
async def test_render_timeline_ffmpeg_failure(service):
    clip = Clip(
        assetId="1",
        url=f"gs://{config_service.GENMEDIA_BUCKET}/video.mp4",
        startTime=0.0,
        duration=5.0,
        offset=0.0,
        trackIndex=0,
        type="video",
    )
    request = TimelineRequest(clips=[clip])

    mock_bucket = MagicMock()
    mock_blob = MagicMock()
    service.storage_client.bucket.return_value = mock_bucket
    mock_bucket.blob.return_value = mock_blob

    with patch("src.workbench.service.subprocess.run") as mock_run:
        mock_ffprobe = MagicMock(
            returncode=0,
            stdout=b'{"streams": [{"codec_type": "video"}]}',
        )
        mock_ffmpeg = MagicMock(returncode=1, stderr=b"FFmpeg error description")
        mock_run.side_effect = [mock_ffprobe, mock_ffmpeg]

        with pytest.raises(RuntimeError, match="FFmpeg failed"):
            await service.render_timeline(request)


@pytest.mark.anyio
async def test_download_asset_empty_url(service):
    with pytest.raises(ValueError, match="Empty URL"):
        await service._download_asset("", "dest")


@pytest.mark.anyio
async def test_download_asset_blob_url(service):
    with pytest.raises(ValueError, match="Cannot render local blob URLs"):
        await service._download_asset("blob:http://example.com", "dest")


@pytest.mark.anyio
async def test_download_asset_unsupported_scheme(service):
    with pytest.raises(ValueError, match="Unsupported scheme"):
        await service._download_asset("ftp://example.com/video.mp4", "dest")


@pytest.mark.anyio
async def test_download_asset_gcs_success(service):
    mock_bucket = MagicMock()
    mock_blob = MagicMock()
    service.storage_client.bucket.return_value = mock_bucket
    mock_bucket.blob.return_value = mock_blob

    valid_uri = f"gs://{config_service.GENMEDIA_BUCKET}/my-blob.mp4"
    await service._download_asset(valid_uri, "dest")
    service.storage_client.bucket.assert_called_once_with(config_service.GENMEDIA_BUCKET)
    mock_bucket.blob.assert_called_once_with("my-blob.mp4")
    mock_blob.download_to_filename.assert_called_once_with("dest")


@pytest.mark.anyio
async def test_download_asset_gcs_failure(service):
    service.storage_client.bucket.side_effect = Exception("GCS connection failure")
    valid_uri = f"gs://{config_service.GENMEDIA_BUCKET}/my-blob.mp4"
    with pytest.raises(Exception, match="GCS connection failure"):
        await service._download_asset(valid_uri, "dest")


# ==============================================================================
# Security & SSRF Regression Test Suite (Feature F7 & F8)
# ==============================================================================

@pytest.mark.anyio
async def test_download_asset_ssrf_metadata_ip_rejected(service):
    """Verifies that requests to GCP Instance Metadata IPv4 address are rejected."""
    url = "http://169.254.169.254/computeMetadata/v1/instance/service-accounts/default/token"
    with pytest.raises(ValueError, match="Unauthorized media URL or storage location"):
        await service._download_asset(url, "dest")


@pytest.mark.anyio
async def test_download_asset_ssrf_metadata_dns_rejected(service):
    """Verifies that requests to metadata.google.internal hostname are rejected."""
    url = "http://metadata.google.internal/computeMetadata/v1/"
    with pytest.raises(ValueError, match="Unauthorized media URL or storage location"):
        await service._download_asset(url, "dest")


@pytest.mark.anyio
async def test_download_asset_ssrf_loopback_ip_rejected(service):
    """Verifies that requests to loopback IPv4 (127.0.0.1) are rejected."""
    url = "http://127.0.0.1:8080/api/admin/secrets"
    with pytest.raises(ValueError, match="Unauthorized media URL or storage location"):
        await service._download_asset(url, "dest")


@pytest.mark.anyio
async def test_download_asset_ssrf_localhost_rejected(service):
    """Verifies that requests to localhost hostname are rejected."""
    url = "http://localhost:8080/api/v1/status"
    with pytest.raises(ValueError, match="Unauthorized media URL or storage location"):
        await service._download_asset(url, "dest")


@pytest.mark.anyio
async def test_download_asset_ssrf_external_http_rejected(service):
    """Verifies that all plaintext http:// URLs are strictly rejected."""
    url = "http://example.com/video.mp4"
    with pytest.raises(ValueError, match="Unauthorized media URL or storage location"):
        await service._download_asset(url, "dest")


@pytest.mark.anyio
async def test_download_asset_ssrf_external_https_rejected(service):
    """Verifies that arbitrary external HTTPS domains are strictly rejected."""
    url = "https://evil-attacker.com/malicious_payload.mp4"
    with pytest.raises(ValueError, match="Unauthorized media URL or storage location"):
        await service._download_asset(url, "dest")


@pytest.mark.anyio
async def test_download_asset_foreign_gcs_bucket_rejected(service):
    """Verifies that gs:// URIs pointing to unauthorized buckets are rejected."""
    foreign_uri = "gs://attacker-controlled-bucket/stolen_credentials.json"
    with pytest.raises(ValueError, match="Unauthorized media URL or storage location"):
        await service._download_asset(foreign_uri, "dest")


@pytest.mark.anyio
async def test_download_asset_foreign_https_bucket_rejected(service):
    """Verifies that HTTPS GCS URLs pointing to unauthorized buckets are rejected."""
    foreign_url = "https://storage.googleapis.com/foreign-bucket/video.mp4"
    with pytest.raises(ValueError, match="Unauthorized media URL or storage location"):
        await service._download_asset(foreign_url, "dest")


@pytest.mark.anyio
async def test_download_asset_path_traversal_rejected(service):
    """Verifies that path traversal sequences (../) in GCS URIs are rejected."""
    traversal_uri = f"gs://{config_service.GENMEDIA_BUCKET}/../../etc/passwd"
    with pytest.raises(ValueError, match="Unauthorized media URL or storage location"):
        await service._download_asset(traversal_uri, "dest")


@pytest.mark.anyio
async def test_download_asset_credentials_in_url_rejected(service):
    """Verifies that embedded credentials in URLs (user:pass@) are rejected."""
    creds_url = f"https://admin:pass@storage.googleapis.com/{config_service.GENMEDIA_BUCKET}/video.mp4"
    with pytest.raises(ValueError, match="Unauthorized media URL or storage location"):
        await service._download_asset(creds_url, "dest")


@pytest.mark.anyio
async def test_download_asset_non_standard_port_rejected(service):
    """Verifies that non-standard HTTPS ports are rejected."""
    port_url = f"https://storage.googleapis.com:8443/{config_service.GENMEDIA_BUCKET}/video.mp4"
    with pytest.raises(ValueError, match="Unauthorized media URL or storage location"):
        await service._download_asset(port_url, "dest")


@pytest.mark.anyio
async def test_download_asset_valid_https_path_style_success(service, tmp_path):
    """Verifies successful download of valid path-style GCS HTTPS URL."""
    valid_https_url = f"https://storage.googleapis.com/{config_service.GENMEDIA_BUCKET}/assets/hero.mp4"
    dest_path = str(tmp_path / "downloaded_hero.mp4")

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = {"content-length": "12"}

    async def mock_aiter(*args, **kwargs):
        yield b"video_data_1"

    mock_response.aiter_bytes = mock_aiter

    mock_stream_ctx = AsyncMock()
    mock_stream_ctx.__aenter__.return_value = mock_response

    mock_client = MagicMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client.stream = MagicMock(return_value=mock_stream_ctx)

    with patch("httpx.AsyncClient", return_value=mock_client):
        await service._download_asset(valid_https_url, dest_path)
        assert os.path.exists(dest_path)
        with open(dest_path, "rb") as f:
            assert f.read() == b"video_data_1"


@pytest.mark.anyio
async def test_download_asset_valid_https_virtual_hosted_style_success(service, tmp_path):
    """Verifies successful download of valid virtual-hosted-style GCS HTTPS URL."""
    valid_https_url = f"https://{config_service.GENMEDIA_BUCKET}.storage.googleapis.com/assets/banner.mp4"
    dest_path = str(tmp_path / "downloaded_banner.mp4")

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = {"content-length": "11"}

    async def mock_aiter(*args, **kwargs):
        yield b"banner_data"

    mock_response.aiter_bytes = mock_aiter

    mock_stream_ctx = AsyncMock()
    mock_stream_ctx.__aenter__.return_value = mock_response

    mock_client = MagicMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client.stream = MagicMock(return_value=mock_stream_ctx)

    with patch("httpx.AsyncClient", return_value=mock_client):
        await service._download_asset(valid_https_url, dest_path)
        assert os.path.exists(dest_path)
        with open(dest_path, "rb") as f:
            assert f.read() == b"banner_data"


@pytest.mark.anyio
async def test_download_asset_https_size_limit_exceeded(service, tmp_path):
    """Verifies that media downloads exceeding the size limit (250MB) are aborted."""
    valid_https_url = f"https://storage.googleapis.com/{config_service.GENMEDIA_BUCKET}/huge_video.mp4"
    dest_path = str(tmp_path / "huge.mp4")

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = {"content-length": str(300 * 1024 * 1024)}

    mock_stream_ctx = AsyncMock()
    mock_stream_ctx.__aenter__.return_value = mock_response

    mock_client = MagicMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client.stream = MagicMock(return_value=mock_stream_ctx)

    with patch("httpx.AsyncClient", return_value=mock_client):
        with pytest.raises(ValueError, match="exceeds maximum"):
            await service._download_asset(valid_https_url, dest_path)
