# Copyright 2025 Google LLC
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
"""Tests for Source Asset Controller."""


from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from src.auth.auth_guard import get_current_user
from src.common.base_dto import MimeTypeEnum
from src.source_assets.dto.source_asset_response_dto import (
    SourceAssetResponseDto,
)
from src.source_assets.schema.source_asset_model import (
    AssetScopeEnum,
    AssetTypeEnum,
)
from src.source_assets.source_asset_controller import router
from src.source_assets.source_asset_service import SourceAssetService
from src.users.user_model import UserModel
from src.workspaces.workspace_auth_guard import WorkspaceAuth


@pytest.fixture(name="mock_user")
def fixture_mock_user():
    return UserModel(
        id=1, email="test@example.com", name="Test User", roles=["user"]
    )


@pytest.fixture(name="mock_service")
def fixture_mock_service():
    service = AsyncMock()
    service.upload_asset = AsyncMock()
    service.convert_to_png = AsyncMock()
    service.list_assets_for_user = AsyncMock()
    service.get_all_vto_assets = AsyncMock()
    service.delete_asset = AsyncMock()
    service.get_asset_by_id = AsyncMock()
    return service


@pytest.fixture(name="mock_workspace_auth")
def fixture_mock_workspace_auth():
    auth = AsyncMock()
    auth.authorize = AsyncMock()
    return auth


@pytest.fixture(name="client")
def fixture_client(mock_user, mock_service, mock_workspace_auth):
    app = FastAPI()
    app.include_router(router)

    # Override dependencies
    app.dependency_overrides[get_current_user] = lambda: mock_user
    app.dependency_overrides[SourceAssetService] = lambda: mock_service
    app.dependency_overrides[WorkspaceAuth] = lambda: mock_workspace_auth

    return TestClient(app)


def test_upload_source_asset_success(
    client,
    mock_service,
    mock_workspace_auth,
    mock_user,
):
    # Setup
    mock_response = SourceAssetResponseDto(
        id=10,
        workspace_id=1,
        user_id=1,
        gcs_uri="gs://b/1",
        original_filename="test.png",
        mime_type=MimeTypeEnum.IMAGE_PNG,
        aspect_ratio="1:1",
        file_hash="h",
        scope=AssetScopeEnum.PRIVATE,
        asset_type=AssetTypeEnum.GENERIC_IMAGE,
        presigned_url="https://signed.url",
        presigned_original_url="",
        presigned_thumbnail_url="",
        user_email="test@example.com",
    )
    mock_service.upload_asset.return_value = mock_response

    files = {"file": ("test.png", b"fake_image_bytes", "image/png")}
    data = {"workspaceId": "1"}

    response = client.post("/api/source_assets/upload", files=files, data=data)

    assert response.status_code == 200
    assert response.json()["id"] == 10
    assert response.json()["presignedUrl"] == "https://signed.url"
    mock_workspace_auth.authorize.assert_called_once()
    mock_service.upload_asset.assert_called_once()


def test_convert_image_to_png_success(client, mock_service):
    mock_service.convert_to_png.return_value = b"png_data"

    files = {"file": ("test.jpg", b"fake_jpg_bytes", "image/jpeg")}

    response = client.post("/api/source_assets/convert-to-png", files=files)

    assert response.status_code == 200
    assert response.content == b"png_data"
    mock_service.convert_to_png.assert_called_once()


def test_list_source_assets_regular_user(client, mock_service, mock_user):
    from src.common.dto.pagination_response_dto import PaginationResponseDto

    mock_response = PaginationResponseDto[SourceAssetResponseDto](
        count=0,
        page=1,
        page_size=10,
        total_pages=0,
        data=[],
    )
    # We mock service to return a dict or object that matches Pydantic dump.
    # FastAPI does the serialization.
    mock_service.list_assets_for_user.return_value = mock_response

    payload = {"limit": 10, "offset": 0}

    response = client.post("/api/source_assets/search", json=payload)

    assert response.status_code == 200
    assert response.json()["data"] == []
    mock_service.list_assets_for_user.assert_called_once()
    # verify regular user forcing target_user_id
    call_args = mock_service.list_assets_for_user.call_args[1]
    assert call_args["target_user_id"] == mock_user.id


def test_delete_source_asset_forbidden_for_user(client, mock_service):
    mock_service.delete_asset.return_value = True

    response = client.delete("/api/source_assets/1")

    assert response.status_code == 403
    mock_service.delete_asset.assert_not_called()


def test_delete_source_asset_admin_role_needed(client, mock_service, mock_user):
    # Update mock_user to resemble Admin
    mock_user.roles = ["admin"]
    mock_service.delete_asset.return_value = True

    response = client.delete("/api/source_assets/1")

    assert response.status_code == 204
    mock_service.delete_asset.assert_called_once_with(1)


def test_delete_source_asset_not_found(client, mock_service, mock_user):
    mock_user.roles = ["admin"]
    mock_service.delete_asset.return_value = False

    response = client.delete("/api/source_assets/999")

    assert response.status_code == 404
    mock_service.delete_asset.assert_called_once_with(999)


@pytest.mark.anyio
async def test_list_source_assets_admin_search_self(
    client, mock_service, mock_user
):
    from src.common.dto.pagination_response_dto import PaginationResponseDto

    mock_user.roles = ["admin"]
    mock_service.list_assets_for_user.return_value = PaginationResponseDto(
        count=0,
        data=[],
        page=1,
        page_size=10,
        total_pages=0,
    )

    payload = {"user_email": "test@example.com"}
    response = client.post("/api/source_assets/search", json=payload)

    assert response.status_code == 200
    call_args = mock_service.list_assets_for_user.call_args[1]
    assert call_args["target_user_id"] == mock_user.id


@pytest.mark.anyio
async def test_list_source_assets_admin_search_other(
    client, mock_service, mock_user
):
    from src.common.dto.pagination_response_dto import PaginationResponseDto

    mock_user.roles = ["admin"]
    mock_service.list_assets_for_user.return_value = PaginationResponseDto(
        count=0,
        data=[],
        page=1,
        page_size=10,
        total_pages=0,
    )

    mock_target_user = MagicMock()
    mock_target_user.id = 99

    # We also need to mock user_repo which is used inside the async task
    # In controller: user_repo: UserRepository = Depends()
    # But Depends() without override will execute. Usually we mock what it does.
    with patch(
        "src.source_assets.source_asset_controller.asyncio.to_thread",
    ) as mock_to_thread:
        mock_to_thread.return_value = mock_target_user

        payload = {"user_email": "other@example.com"}
        response = client.post("/api/source_assets/search", json=payload)

        assert response.status_code == 200
        call_args = mock_service.list_assets_for_user.call_args[1]
        assert call_args["target_user_id"] == 99


@pytest.mark.anyio
async def test_list_source_assets_admin_search_other_not_found(
    client,
    mock_service,
    mock_user,
):
    mock_user.roles = ["admin"]
    with patch(
        "src.source_assets.source_asset_controller.asyncio.to_thread",
    ) as mock_to_thread:
        mock_to_thread.return_value = None

        payload = {"user_email": "missing@example.com"}
        response = client.post("/api/source_assets/search", json=payload)
        assert response.status_code == 404


def test_get_vto_assets_exception(client, mock_service):
    mock_service.get_all_vto_assets.side_effect = Exception("Service error")
    response = client.get("/api/source_assets/vto-assets")
    assert response.status_code == 500


def test_get_source_asset_not_found(client, mock_service):
    mock_service.get_asset_by_id.return_value = None
    response = client.get("/api/source_assets/999")
    assert response.status_code == 404


def test_upload_source_asset_oversized_image_rejected_413(client):
    """Verifies that an image upload exceeding 25MB is rejected with HTTP 413."""
    oversized_data = b"x" * (26 * 1024 * 1024)
    files = {"file": ("large.png", oversized_data, "image/png")}
    data = {"workspaceId": "1"}

    response = client.post("/api/source_assets/upload", files=files, data=data)
    assert response.status_code == 413
    assert "File size exceeds maximum allowable limit" in response.json()["detail"]


def test_upload_source_asset_zero_byte_file_rejected_400(client):
    """Verifies that a zero-byte file upload is rejected with HTTP 400."""
    files = {"file": ("empty.png", b"", "image/png")}
    data = {"workspaceId": "1"}

    response = client.post("/api/source_assets/upload", files=files, data=data)
    assert response.status_code == 400
    assert "Cannot upload an empty file" in response.json()["detail"]


def test_convert_to_png_oversized_rejected_413(client):
    """Verifies that an image for conversion exceeding 25MB is rejected with HTTP 413."""
    oversized_data = b"x" * (26 * 1024 * 1024)
    files = {"file": ("large.jpg", oversized_data, "image/jpeg")}

    response = client.post("/api/source_assets/convert-to-png", files=files)
    assert response.status_code == 413
    assert "File size exceeds maximum allowable limit" in response.json()["detail"]


def test_convert_to_png_zero_byte_rejected_400(client):
    """Verifies that a zero-byte file for conversion is rejected with HTTP 400."""
    files = {"file": ("empty.jpg", b"", "image/jpeg")}

    response = client.post("/api/source_assets/convert-to-png", files=files)
    assert response.status_code == 400
    assert "Cannot upload an empty file" in response.json()["detail"]


def test_upload_source_asset_oversized_video_rejected_413(client):
    """Verifies that a video upload exceeding 100MB is rejected with HTTP 413."""
    oversized_video = b"v" * (101 * 1024 * 1024)
    files = {"file": ("large.mp4", oversized_video, "video/mp4")}
    data = {"workspaceId": "1", "assetType": "generic_video"}

    response = client.post("/api/source_assets/upload", files=files, data=data)
    assert response.status_code == 413
    assert "File size exceeds maximum allowable limit" in response.json()["detail"]


@pytest.mark.anyio
async def test_convert_to_png_decompression_bomb_rejected():
    """Verifies that an image exceeding 40MP raises HTTP 400 in SourceAssetService."""
    import io
    from PIL import Image as PILImage
    from fastapi import UploadFile

    img = PILImage.new("RGB", (7000, 7000), color="blue")
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)

    upload_file = UploadFile(file=buf, filename="bomb.jpg")
    service = SourceAssetService(gcs_service=MagicMock())

    with pytest.raises(HTTPException) as exc_info:
        await service.convert_to_png(upload_file)

    assert exc_info.value.status_code == 400
    assert "exceeds" in exc_info.value.detail.lower()


@pytest.mark.anyio
async def test_convert_to_png_empty_file_rejected():
    """Verifies that an empty file raises HTTP 400 and is not masked as 500."""
    import io
    from fastapi import UploadFile

    upload_file = UploadFile(file=io.BytesIO(b""), filename="empty.jpg")
    service = SourceAssetService(gcs_service=MagicMock())

    with pytest.raises(HTTPException) as exc_info:
        await service.convert_to_png(upload_file)

    assert exc_info.value.status_code == 400
    assert "empty file" in exc_info.value.detail.lower()


@pytest.mark.anyio
async def test_upload_asset_decompression_bomb_rejected(mock_user):
    """Verifies that an image exceeding decompression limits raises HTTP 400 in upload_asset."""
    import io
    from PIL import Image as PILImage

    img = PILImage.new("RGB", (7000, 7000), color="blue")
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    bomb_bytes = buf.getvalue()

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

    with pytest.raises(HTTPException) as exc_info:
        await service.upload_asset(
            user=mock_user,
            file_bytes=bomb_bytes,
            filename="bomb.jpg",
            workspace_id=1,
            mime_type="image/jpeg",
        )

    assert exc_info.value.status_code == 400
    assert "decompression bomb" in exc_info.value.detail.lower()

