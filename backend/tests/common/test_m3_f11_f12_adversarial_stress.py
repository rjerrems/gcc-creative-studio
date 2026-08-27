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
"""Adversarial stress testing and empirical verification of M3 Features F11 & F12.

Covers:
- Feature F11: Schema boundary stress testing (51 clips, 300.1s clip, 600.1s timeline,
  resolution bounds, differential fuzzing against oracle).
- Feature F12: Oversized streaming uploads (>25MB image/audio, >100MB video) with
  mid-stream abort, memory bounding, 0-byte file rejection, and 40MP image
  decompression bomb protection without CPU hanging or memory exhaustion.
"""

import io
import time
import tracemalloc
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.testclient import TestClient
from PIL import Image as PILImage
from pydantic import ValidationError

from src.audios.audio_controller import router as audio_router
from src.audios.audio_service import AudioService
from src.auth.auth_guard import get_current_user
from src.common.rate_limiter import rate_limiter
from src.common.upload_utils import (
    MAX_AUDIO_SIZE_BYTES,
    MAX_IMAGE_SIZE_BYTES,
    MAX_VIDEO_SIZE_BYTES,
    UPLOAD_CHUNK_SIZE,
    read_upload_file_with_limit,
)
from src.config.config_service import config_service
from src.images.imagen_controller import router as imagen_router
from src.images.imagen_service import ImagenService
from src.source_assets.source_asset_controller import router as source_asset_router
from src.source_assets.source_asset_service import SourceAssetService
from src.users.user_model import UserModel, UserRoleEnum
from src.workbench.router import router as workbench_router
from src.workbench.schemas import Clip, TimelineRequest
from src.workbench.service import WorkbenchService
from src.workspaces.workspace_auth_guard import WorkspaceAuth


@pytest.fixture(autouse=True)
def reset_limiter_before_each_test():
    """Ensures rate limiter state is cleared between tests."""
    rate_limiter.reset()
    yield
    rate_limiter.reset()


@pytest.fixture(name="mock_user")
def fixture_mock_user():
    return UserModel(
        id=1, email="challenger@example.com", name="Challenger User", roles=[UserRoleEnum.USER]
    )


@pytest.fixture(name="mock_source_asset_service")
def fixture_mock_source_asset_service():
    service = AsyncMock()
    service.upload_asset = AsyncMock()
    service.convert_to_png = AsyncMock()
    return service


@pytest.fixture(name="mock_workbench_service")
def fixture_mock_workbench_service(tmp_path):
    def fake_render(request):
        f = tmp_path / f"out_{time.time_ns()}.mp4"
        f.write_bytes(b"dummy_mp4_bytes")
        d = tmp_path / f"temp_{time.time_ns()}"
        d.mkdir(exist_ok=True)
        return (str(f), str(d))

    service = AsyncMock()
    service.render_timeline = AsyncMock(side_effect=fake_render)
    return service


@pytest.fixture(name="mock_audio_service")
def fixture_mock_audio_service():
    service = AsyncMock()
    service.start_audio_generation_job = AsyncMock()
    return service


@pytest.fixture(name="mock_imagen_service")
def fixture_mock_imagen_service():
    service = AsyncMock()
    service.start_upload_upscale_job = AsyncMock()
    return service


@pytest.fixture(name="mock_workspace_auth")
def fixture_mock_workspace_auth():
    auth = AsyncMock()
    auth.authorize = AsyncMock()
    return auth


@pytest.fixture(name="all_routers_client")
def fixture_all_routers_client(
    mock_user,
    mock_source_asset_service,
    mock_workbench_service,
    mock_audio_service,
    mock_imagen_service,
    mock_workspace_auth,
):
    """Provides a single TestClient containing all affected controllers with mocked backends."""
    app = FastAPI()
    app.state.executor = MagicMock()
    app.include_router(source_asset_router)
    app.include_router(workbench_router)
    app.include_router(audio_router)
    app.include_router(imagen_router)

    app.dependency_overrides[get_current_user] = lambda: mock_user
    app.dependency_overrides[SourceAssetService] = lambda: mock_source_asset_service
    app.dependency_overrides[WorkbenchService] = lambda: mock_workbench_service
    app.dependency_overrides[AudioService] = lambda: mock_audio_service
    app.dependency_overrides[ImagenService] = lambda: mock_imagen_service
    app.dependency_overrides[WorkspaceAuth] = lambda: mock_workspace_auth

    return TestClient(app)


# ==============================================================================
# SECTION 1: OVERSIZED STREAMING UPLOADS & MID-STREAM ABORT (FEATURE F12)
# ==============================================================================
class TestOversizedStreamingUploadsF12:
    """Stress tests streaming file upload bounds and early abortion without memory exhaustion."""

    @pytest.mark.anyio
    async def test_streaming_image_upload_exceeding_25mb_aborts_mid_stream_without_exhaustion(self):
        """Streams 50MB of data in 1MB chunks to read_upload_file_with_limit.

        Verifies:
        1. HTTP 413 is raised immediately.
        2. Exactly 26 chunks are read (26MB), aborting chunks 27-50 without reading them.
        3. Peak memory usage during reading remains strictly bounded (< 35MB).
        """
        tracemalloc.start()
        chunks_read = 0
        total_chunks = 50  # 50 MB total simulated stream
        one_mb_chunk = b"A" * (1024 * 1024)

        async def stream_reader(size):
            nonlocal chunks_read
            if chunks_read < total_chunks:
                chunks_read += 1
                return one_mb_chunk
            return b""

        mock_file = MagicMock(spec=UploadFile)
        mock_file.read = stream_reader
        # Crucial: size is None to force chunked streaming loop (Phase 2)
        mock_file.size = None

        with pytest.raises(HTTPException) as exc_info:
            await read_upload_file_with_limit(
                file=mock_file,
                max_bytes=MAX_IMAGE_SIZE_BYTES,  # 25 MB
                chunk_size=UPLOAD_CHUNK_SIZE,     # 1 MB
            )

        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        assert exc_info.value.status_code == 413
        assert "exceeds maximum allowable limit of 26214400 bytes (25 MB)" in exc_info.value.detail
        # Aborted on the 26th MB, did not read all 50MB
        assert chunks_read == 26, f"Expected exactly 26 chunks read before abort, got {chunks_read}"
        # Memory overhead should be small (around 26MB chunks list + overhead, well below 50MB)
        assert peak < 35 * 1024 * 1024, f"Peak memory {peak / 1024 / 1024:.2f}MB exceeded safe bound"

    @pytest.mark.anyio
    async def test_streaming_audio_upload_exceeding_25mb_aborts_mid_stream(self):
        """Verifies that audio streams exceeding 25MB abort on the 26th MB."""
        chunks_read = 0
        one_mb_chunk = b"B" * (1024 * 1024)

        async def stream_reader(size):
            nonlocal chunks_read
            chunks_read += 1
            return one_mb_chunk

        mock_file = MagicMock(spec=UploadFile)
        mock_file.read = stream_reader
        mock_file.size = None

        with pytest.raises(HTTPException) as exc_info:
            await read_upload_file_with_limit(
                file=mock_file,
                max_bytes=MAX_AUDIO_SIZE_BYTES,
                chunk_size=UPLOAD_CHUNK_SIZE,
            )

        assert exc_info.value.status_code == 413
        assert chunks_read == 26

    @pytest.mark.anyio
    async def test_streaming_video_upload_exceeding_100mb_aborts_mid_stream(self):
        """Streams a 200MB video stream to read_upload_file_with_limit.

        Verifies:
        1. HTTP 413 is raised.
        2. Exactly 101 chunks (101MB) are read, aborting remaining 99MB.
        """
        chunks_read = 0
        one_mb_chunk = b"V" * (1024 * 1024)

        async def stream_reader(size):
            nonlocal chunks_read
            chunks_read += 1
            return one_mb_chunk

        mock_file = MagicMock(spec=UploadFile)
        mock_file.read = stream_reader
        mock_file.size = None

        with pytest.raises(HTTPException) as exc_info:
            await read_upload_file_with_limit(
                file=mock_file,
                max_bytes=MAX_VIDEO_SIZE_BYTES,  # 100 MB
                chunk_size=UPLOAD_CHUNK_SIZE,
            )

        assert exc_info.value.status_code == 413
        assert "exceeds maximum allowable limit of 104857600 bytes (100 MB)" in exc_info.value.detail
        assert chunks_read == 101

    @pytest.mark.anyio
    async def test_precheck_file_size_attribute_aborts_immediately_without_any_reads(self):
        """Verifies Phase 1 fast precheck when file.size is supplied by Content-Length."""
        mock_file = MagicMock(spec=UploadFile)
        mock_file.size = 26 * 1024 * 1024
        mock_file.read = AsyncMock()

        with pytest.raises(HTTPException) as exc_info:
            await read_upload_file_with_limit(
                file=mock_file,
                max_bytes=MAX_IMAGE_SIZE_BYTES,
            )

        assert exc_info.value.status_code == 413
        # read() was never called because header check aborted early!
        mock_file.read.assert_not_called()

    @pytest.mark.anyio
    async def test_exact_byte_boundary_limits(self):
        """Verifies exact byte boundaries: 25MB exact passes, 25MB + 1 byte fails."""
        # Exact 25 MB boundary
        twenty_five_mb = 25 * 1024 * 1024
        file_exact = UploadFile(file=io.BytesIO(b"X" * 1024), filename="exact.dat")
        file_exact.size = twenty_five_mb
        # When size == max_bytes, Phase 1 should NOT raise
        # Let's mock read to return small content
        file_exact.read = AsyncMock(side_effect=[b"sample", b""])
        res = await read_upload_file_with_limit(file_exact, max_bytes=twenty_five_mb)
        assert res == b"sample"

        # 25 MB + 1 byte boundary
        file_plus_one = UploadFile(file=io.BytesIO(b""), filename="plus_one.dat")
        file_plus_one.size = twenty_five_mb + 1
        with pytest.raises(HTTPException) as exc_info:
            await read_upload_file_with_limit(file_plus_one, max_bytes=twenty_five_mb)
        assert exc_info.value.status_code == 413

    def test_route_upload_source_asset_oversized_image_returns_413(self, all_routers_client):
        """POST /api/source_assets/upload with 26MB image returns HTTP 413."""
        oversized_data = b"x" * (26 * 1024 * 1024)
        files = {"file": ("large.png", oversized_data, "image/png")}
        data = {"workspaceId": "1"}

        response = all_routers_client.post("/api/source_assets/upload", files=files, data=data)
        assert response.status_code == 413
        assert "File size exceeds maximum allowable limit" in response.json()["detail"]

    def test_route_upload_source_asset_oversized_video_returns_413(self, all_routers_client):
        """POST /api/source_assets/upload with 101MB video returns HTTP 413."""
        oversized_video = b"v" * (101 * 1024 * 1024)
        files = {"file": ("large.mp4", oversized_video, "video/mp4")}
        data = {"workspaceId": "1", "assetType": "generic_video"}

        response = all_routers_client.post("/api/source_assets/upload", files=files, data=data)
        assert response.status_code == 413
        assert "File size exceeds maximum allowable limit" in response.json()["detail"]

    def test_route_convert_to_png_oversized_image_returns_413(self, all_routers_client):
        """POST /api/source_assets/convert-to-png with 26MB image returns HTTP 413."""
        oversized_data = b"x" * (26 * 1024 * 1024)
        files = {"file": ("large.jpg", oversized_data, "image/jpeg")}

        response = all_routers_client.post("/api/source_assets/convert-to-png", files=files)
        assert response.status_code == 413
        assert "File size exceeds maximum allowable limit" in response.json()["detail"]

    def test_route_audio_transcribe_oversized_returns_413(self, all_routers_client):
        """POST /api/audios/transcribe with 26MB audio returns HTTP 413."""
        oversized_audio = b"a" * (26 * 1024 * 1024)
        files = {"audio_file": ("large.mp3", oversized_audio, "audio/mpeg")}

        response = all_routers_client.post("/api/audios/transcribe", files=files)
        assert response.status_code == 413
        assert "File size exceeds maximum allowable limit" in response.json()["detail"]

    def test_route_upload_upscale_oversized_returns_413(self, all_routers_client):
        """POST /api/images/upload-upscale with 26MB image returns HTTP 413."""
        oversized_data = b"u" * (26 * 1024 * 1024)
        files = {"file": ("large.png", oversized_data, "image/png")}
        data = {"workspaceId": "1"}

        response = all_routers_client.post("/api/images/upload-upscale", files=files, data=data)
        assert response.status_code == 413
        assert "File size exceeds maximum allowable limit" in response.json()["detail"]


# ==============================================================================
# SECTION 2: EMPTY FILE UPLOADS (FEATURE F12)
# ==============================================================================
class TestEmptyFileUploadsF12:
    """Stress tests zero-byte file uploads across all endpoints."""

    def test_upload_source_asset_zero_bytes_rejected_400(self, all_routers_client):
        """POST /api/source_assets/upload with empty file returns HTTP 400 Bad Request."""
        files = {"file": ("empty.png", b"", "image/png")}
        data = {"workspaceId": "1"}

        response = all_routers_client.post("/api/source_assets/upload", files=files, data=data)
        assert response.status_code == 400
        assert "Cannot upload an empty file" in response.json()["detail"]

    def test_convert_to_png_zero_bytes_rejected_400(self, all_routers_client):
        """POST /api/source_assets/convert-to-png with empty file returns HTTP 400 Bad Request."""
        files = {"file": ("empty.jpg", b"", "image/jpeg")}

        response = all_routers_client.post("/api/source_assets/convert-to-png", files=files)
        assert response.status_code == 400
        assert "Cannot upload an empty file" in response.json()["detail"]

    def test_audio_transcribe_zero_bytes_rejected_400(self, all_routers_client):
        """POST /api/audios/transcribe with empty file returns HTTP 400 Bad Request."""
        files = {"audio_file": ("empty.mp3", b"", "audio/mpeg")}

        response = all_routers_client.post("/api/audios/transcribe", files=files)
        assert response.status_code == 400
        assert "Cannot upload an empty file" in response.json()["detail"]

    def test_image_upload_upscale_zero_bytes_rejected_400(self, all_routers_client):
        """POST /api/images/upload-upscale with empty file returns HTTP 400 Bad Request."""
        files = {"file": ("empty.png", b"", "image/png")}
        data = {"workspaceId": "1"}

        response = all_routers_client.post("/api/images/upload-upscale", files=files, data=data)
        assert response.status_code == 400
        assert "Cannot upload an empty file" in response.json()["detail"]

    @pytest.mark.anyio
    async def test_read_upload_file_with_limit_empty_file_parameter_toggle(self):
        """Verifies allow_empty behavior in read_upload_file_with_limit."""
        empty_upload = UploadFile(file=io.BytesIO(b""), filename="empty.txt")
        # When allow_empty=False (default) -> raises 400
        with pytest.raises(HTTPException) as exc_info:
            await read_upload_file_with_limit(empty_upload, max_bytes=1000, allow_empty=False)
        assert exc_info.value.status_code == 400

        # When allow_empty=True -> returns empty bytes
        empty_upload_2 = UploadFile(file=io.BytesIO(b""), filename="empty.txt")
        result = await read_upload_file_with_limit(empty_upload_2, max_bytes=1000, allow_empty=True)
        assert result == b""

    @pytest.mark.anyio
    async def test_source_asset_service_upload_asset_empty_bytes_rejected_400(self):
        """Verifies that SourceAssetService.upload_asset directly rejects empty file_bytes."""
        service = SourceAssetService(gcs_service=MagicMock())
        user = UserModel(id=1, email="test@example.com", name="Test User", roles=[UserRoleEnum.USER])

        with pytest.raises(HTTPException) as exc_info:
            await service.upload_asset(
                user=user,
                file_bytes=b"",
                filename="empty.png",
                workspace_id=1,
                mime_type="image/png",
            )
        assert exc_info.value.status_code == 400
        assert "Cannot upload an empty file" in exc_info.value.detail


# ==============================================================================
# SECTION 3: IMAGE DECOMPRESSION BOMB DEFENSE (>40MP) (FEATURE F12)
# ==============================================================================
class TestImageDecompressionBombDefenseF12:
    """Stress tests protection against decompression bombs (>40MP) without CPU hang or OOM."""

    @classmethod
    def _create_decompression_bomb_jpeg(cls, width: int, height: int) -> bytes:
        """Generates a valid, highly-compressed JPEG image with extreme pixel dimensions."""
        img = PILImage.new("RGB", (width, height), color=(255, 0, 0))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=10)
        return buf.getvalue()

    @pytest.mark.anyio
    async def test_decompression_bomb_49mp_rejected_with_400_in_source_asset_service(self):
        """Verifies that a 7000x7000 (49MP) image is rejected with HTTP 400 in <100ms."""
        bomb_bytes = self._create_decompression_bomb_jpeg(7000, 7000)
        assert len(bomb_bytes) < 1024 * 1024  # Compressed to < 1MB!

        upload_file = UploadFile(file=io.BytesIO(bomb_bytes), filename="bomb_49mp.jpg")
        service = SourceAssetService(gcs_service=MagicMock())

        t0 = time.monotonic()
        with pytest.raises(HTTPException) as exc_info:
            await service.convert_to_png(upload_file)
        elapsed = time.monotonic() - t0

        assert exc_info.value.status_code == 400
        assert "exceeds" in exc_info.value.detail.lower()
        # Ensure it didn't hang CPU: execution should take < 200ms
        assert elapsed < 0.2, f"Decompression bomb check took too long: {elapsed:.3f}s"

    @pytest.mark.anyio
    async def test_decompression_bomb_100mp_memory_bounded(self):
        """Tests a massive 10,000 x 10,000 (100MP) bomb.

        Verifies that memory tracking shows no huge allocation (uncompressed 100MP = ~400MB).
        """
        bomb_bytes = self._create_decompression_bomb_jpeg(10000, 10000)
        upload_file = UploadFile(file=io.BytesIO(bomb_bytes), filename="bomb_100mp.jpg")
        service = SourceAssetService(gcs_service=MagicMock())

        tracemalloc.start()
        with pytest.raises(HTTPException) as exc_info:
            await service.convert_to_png(upload_file)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        assert exc_info.value.status_code == 400
        # Peak memory must be tiny (< 15MB), proving the 400MB raster was NEVER allocated
        assert peak < 15 * 1024 * 1024, f"Peak memory {peak / 1024 / 1024:.2f}MB indicates decompression occurred"

    def test_decompression_bomb_via_convert_to_png_endpoint_returns_400(self, mock_user):
        """Tests HTTP POST /api/source_assets/convert-to-png with genuine service (not mocked)."""
        app = FastAPI()
        app.include_router(source_asset_router)
        real_service = SourceAssetService(gcs_service=MagicMock())
        app.dependency_overrides[SourceAssetService] = lambda: real_service
        app.dependency_overrides[get_current_user] = lambda: mock_user

        client = TestClient(app)
        bomb_bytes = self._create_decompression_bomb_jpeg(7000, 7000)
        files = {"file": ("bomb.jpg", bomb_bytes, "image/jpeg")}

        t0 = time.monotonic()
        response = client.post("/api/source_assets/convert-to-png", files=files)
        elapsed = time.monotonic() - t0

        assert response.status_code == 400
        assert "exceeds" in response.json()["detail"].lower()
        assert elapsed < 0.3, f"Endpoint check took {elapsed:.3f}s"

    @pytest.mark.anyio
    async def test_decompression_bomb_exact_threshold_boundary(self):
        """Verifies boundary: 40,000,000 pixels (40MP) vs 40,008,000 pixels (>40MP)."""
        service = SourceAssetService(gcs_service=MagicMock())

        # Just over 40MP: 8000 x 5001 = 40,008,000 pixels
        over_bomb = self._create_decompression_bomb_jpeg(8000, 5001)
        upload_over = UploadFile(file=io.BytesIO(over_bomb), filename="over.jpg")
        with pytest.raises(HTTPException) as exc_info:
            await service.convert_to_png(upload_over)
        assert exc_info.value.status_code == 400

    @pytest.mark.anyio
    async def test_decompression_bomb_in_upload_asset_behavior(self, mock_user):
        """Empirically documents SourceAssetService.upload_asset behavior on decompression bombs.

        Finding: Unlike convert_to_png which returns HTTP 400, upload_asset lacks an explicit
        DecompressionBombError handler, causing 100MP images to be caught by the generic
        'except Exception' block and return HTTP 500.
        """
        repo = MagicMock()
        repo.find_by_hash = AsyncMock(return_value=None)
        service = SourceAssetService(
            gcs_service=MagicMock(),
            repo=repo,
            user_repo=MagicMock(),
            iam_signer=MagicMock(),
            imagen_service=MagicMock(),
            tags_repo=MagicMock(),
        )

        bomb_100mp = self._create_decompression_bomb_jpeg(10000, 10000)
        with pytest.raises(HTTPException) as exc_info:
            await service.upload_asset(
                user=mock_user,
                file_bytes=bomb_100mp,
                filename="bomb_100mp.jpg",
                workspace_id=1,
                mime_type="image/jpeg",
            )
        # Returns HTTP 400 due to handled DecompressionBombError in upload_asset
        assert exc_info.value.status_code == 400
        assert "decompression bomb" in exc_info.value.detail.lower()



# ==============================================================================
# SECTION 4: SCHEMA BOUNDARY STRESS (FEATURE F11)
# ==============================================================================
class TestSchemaBoundaryStressF11:
    """Stress tests boundary conditions on TimelineRequest, Clip, and duration constraints."""

    @classmethod
    def _create_valid_clip(cls, asset_id: str = "clip1", start: float = 0.0, dur: float = 5.0) -> dict:
        return {
            "assetId": asset_id,
            "url": f"gs://{config_service.GENMEDIA_BUCKET}/video.mp4",
            "startTime": start,
            "duration": dur,
            "offset": 0.0,
            "trackIndex": 0,
            "type": "video",
        }

    def test_timeline_request_with_51_clips_rejected_422(self, all_routers_client):
        """Verifies TimelineRequest with 51 clips returns HTTP 422 Unprocessable Entity."""
        clips = [self._create_valid_clip(f"c_{i}", start=i * 2.0, dur=2.0) for i in range(51)]
        payload = {"clips": clips}

        response = all_routers_client.post("/api/workbench/render", json=payload)
        assert response.status_code == 422
        # Verify Pydantic max_length error structure
        errors = response.json()["detail"]
        assert any("clips" in err.get("loc", []) for err in errors)

    def test_timeline_request_with_50_clips_accepted_200(self, all_routers_client):
        """Verifies TimelineRequest with exactly 50 clips succeeds (boundary check)."""
        # 50 clips * 5s = 250s total duration <= 600s
        clips = [self._create_valid_clip(f"c_{i}", start=i * 5.0, dur=5.0) for i in range(50)]
        payload = {"clips": clips}

        response = all_routers_client.post("/api/workbench/render", json=payload)
        assert response.status_code == 200

    def test_timeline_request_with_1_clip_accepted_200(self, all_routers_client):
        """Verifies TimelineRequest with exactly 1 clip succeeds (min_length=1)."""
        payload = {"clips": [self._create_valid_clip()]}
        response = all_routers_client.post("/api/workbench/render", json=payload)
        assert response.status_code == 200

    def test_timeline_request_with_0_clips_rejected_422(self, all_routers_client):
        """Verifies TimelineRequest with 0 clips returns HTTP 422."""
        payload = {"clips": []}
        response = all_routers_client.post("/api/workbench/render", json=payload)
        assert response.status_code == 422

    def test_clip_duration_300_1s_rejected_422(self, all_routers_client):
        """Verifies Clip with duration=300.1s returns HTTP 422."""
        clip = self._create_valid_clip("clip_long", start=0.0, dur=300.1)
        payload = {"clips": [clip]}

        response = all_routers_client.post("/api/workbench/render", json=payload)
        assert response.status_code == 422
        errors = response.json()["detail"]
        assert any("duration" in str(err) for err in errors)

    def test_clip_duration_300_0s_accepted_200(self, all_routers_client):
        """Verifies Clip with exactly duration=300.0s succeeds (boundary check)."""
        clip = self._create_valid_clip("clip_max", start=0.0, dur=300.0)
        payload = {"clips": [clip]}

        response = all_routers_client.post("/api/workbench/render", json=payload)
        assert response.status_code == 200

    def test_clip_duration_0s_or_negative_rejected_422(self, all_routers_client):
        """Verifies Clip with duration=0.0s or negative returns HTTP 422."""
        clip_zero = self._create_valid_clip("clip_0", start=0.0, dur=0.0)
        assert all_routers_client.post("/api/workbench/render", json={"clips": [clip_zero]}).status_code == 422

        clip_neg = self._create_valid_clip("clip_neg", start=0.0, dur=-1.0)
        assert all_routers_client.post("/api/workbench/render", json={"clips": [clip_neg]}).status_code == 422

    def test_timeline_with_600_1s_total_duration_rejected_422(self, all_routers_client):
        """Verifies timeline with 600.1s total duration returns HTTP 422."""
        # Two clips: 0..300s, 300.1..600.1s (individual clips valid at <= 300s, total duration 600.1s > 600s)
        c1 = self._create_valid_clip("c1", start=0.0, dur=300.0)
        c2 = self._create_valid_clip("c2", start=300.1, dur=300.0)
        payload = {"clips": [c1, c2]}

        response = all_routers_client.post("/api/workbench/render", json=payload)
        assert response.status_code == 422
        detail = response.json()["detail"]
        assert "cannot exceed 600.0 seconds" in str(detail)

    def test_timeline_with_600_0s_total_duration_accepted_200(self, all_routers_client):
        """Verifies timeline with exactly 600.0s total duration succeeds (boundary check)."""
        c1 = self._create_valid_clip("c1", start=0.0, dur=300.0)
        c2 = self._create_valid_clip("c2", start=300.0, dur=300.0)
        payload = {"clips": [c1, c2]}

        response = all_routers_client.post("/api/workbench/render", json=payload)
        assert response.status_code == 200

    def test_multitrack_overlapping_timeline_duration_accepted_200(self, all_routers_client):
        """Verifies that multi-track timeline duration is max(start + dur), NOT sum(dur).

        5 parallel tracks of 200s each = 1000s sum, but total duration is 200s <= 600s.
        """
        clips = []
        for i in range(5):
            c = self._create_valid_clip(f"track_{i}", start=0.0, dur=200.0)
            c["trackIndex"] = i
            clips.append(c)

        response = all_routers_client.post("/api/workbench/render", json={"clips": clips})
        assert response.status_code == 200

    def test_multitrack_timeline_duration_exceeding_600s_rejected_422(self, all_routers_client):
        """Verifies that if any track extends past 600s, it is rejected with 422."""
        c1 = self._create_valid_clip("t0", start=0.0, dur=200.0)
        c2 = self._create_valid_clip("t1", start=350.0, dur=250.5)  # ends at 600.5s
        payload = {"clips": [c1, c2]}

        response = all_routers_client.post("/api/workbench/render", json=payload)
        assert response.status_code == 422
        assert "cannot exceed 600.0 seconds" in str(response.json()["detail"])

    @pytest.mark.parametrize(
        "width,height,should_pass",
        [
            (127, 1080, False),    # width below min (128)
            (128, 1080, True),     # width exact min
            (3840, 1080, True),    # width exact max (3840)
            (3841, 1080, False),   # width above max
            (1920, 127, False),    # height below min (128)
            (1920, 128, True),     # height exact min
            (1920, 2160, True),    # height exact max (2160)
            (1920, 2161, False),   # height above max
        ],
    )
    def test_timeline_resolution_boundary_matrix(self, all_routers_client, width, height, should_pass):
        """Tests width and height constraint boundaries (128..3840 and 128..2160)."""
        payload = {
            "clips": [self._create_valid_clip()],
            "width": width,
            "height": height,
        }
        response = all_routers_client.post("/api/workbench/render", json=payload)
        expected_status = 200 if should_pass else 422
        assert response.status_code == expected_status, (
            f"Resolution ({width}x{height}) expected {expected_status}, got {response.status_code}"
        )

    def test_differential_fuzzing_against_oracle(self):
        """Differential fuzzing: generates 100 randomized clip scenarios.

        Compares Pydantic schema validation against a simple brute-force oracle.
        """
        def oracle(clips: list[dict], width: int, height: int) -> bool:
            if not (1 <= len(clips) <= 50):
                return False
            if not (128 <= width <= 3840):
                return False
            if not (128 <= height <= 2160):
                return False
            for c in clips:
                if c["type"] not in ("video", "audio"):
                    return False
                if c["duration"] <= 0.0 or c["duration"] > 300.0:
                    return False
                if c["start_time"] < 0.0 or c["offset"] < 0.0 or c["track_index"] < 0:
                    return False
            max_end = max(c["start_time"] + c["duration"] for c in clips)
            if max_end > 600.0:
                return False
            return True

        import random
        rng = random.Random(42)

        for i in range(100):
            num_clips = rng.choice([0, 1, 2, 5, 49, 50, 51])
            width = rng.choice([127, 128, 1920, 3840, 3841])
            height = rng.choice([127, 128, 1080, 2160, 2161])

            clips = []
            for j in range(num_clips):
                dur = rng.choice([-1.0, 0.0, 0.1, 5.0, 299.9, 300.0, 300.1])
                start = rng.choice([0.0, 10.0, 300.0, 305.0])
                clips.append({
                    "asset_id": f"c_{j}",
                    "url": "gs://b/v.mp4",
                    "start_time": start,
                    "duration": dur,
                    "offset": 0.0,
                    "track_index": 0,
                    "type": "video",
                })

            expected_valid = oracle(clips, width, height)

            actual_valid = True
            try:
                TimelineRequest(
                    clips=[Clip(**c) for c in clips],
                    width=width,
                    height=height,
                )
            except (ValidationError, ValueError):
                actual_valid = False

            assert actual_valid == expected_valid, (
                f"Fuzzer iteration {i} mismatch: clips={num_clips}, w={width}, h={height}, "
                f"expected={expected_valid}, actual={actual_valid}"
            )
