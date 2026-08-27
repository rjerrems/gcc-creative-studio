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
"""Tests for Workbench Router."""


from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.auth.auth_guard import get_current_user
from src.common.rate_limiter import rate_limiter
from src.config.config_service import config_service
from src.users.user_model import UserModel, UserRoleEnum
from src.workbench.router import router, cleanup_temp_dir
from src.workbench.service import WorkbenchService


@pytest.fixture(autouse=True)
def reset_rate_limiter():
    rate_limiter.reset()
    yield
    rate_limiter.reset()


@pytest.fixture(name="mock_workbench_service")
def fixture_mock_workbench_service():
    service = AsyncMock()
    service.render_timeline = AsyncMock()
    return service


@pytest.fixture(name="mock_user")
def fixture_mock_user():
    """Provides a mock regular user for workbench testing."""
    return UserModel(
        id=1,
        email="workbench_user@example.com",
        roles=[UserRoleEnum.USER],
        name="Workbench User",
    )


@pytest.fixture(name="client")
def fixture_client(mock_workbench_service, mock_user):
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[WorkbenchService] = lambda: mock_workbench_service
    app.dependency_overrides[get_current_user] = lambda: mock_user
    return TestClient(app)


def test_cleanup_temp_dir_success():
    with patch("src.workbench.router.shutil.rmtree") as mock_rmtree:
        cleanup_temp_dir("/fake/temp/dir")
        mock_rmtree.assert_called_once_with("/fake/temp/dir")


def test_cleanup_temp_dir_failure():
    with patch(
        "src.workbench.router.shutil.rmtree",
        side_effect=Exception("mock error"),
    ):
        # Should catch and handle error without raising
        cleanup_temp_dir("/fake/temp/dir")


def test_render_timeline_route_success(client, mock_workbench_service):
    mock_workbench_service.render_timeline.return_value = (
        "/fake/output.mp4",
        "/fake/temp/dir",
    )

    payload = {
        "clips": [
            {
                "assetId": "1",
                "url": f"gs://{config_service.GENMEDIA_BUCKET}/video.mp4",
                "startTime": 0.0,
                "duration": 5.0,
                "offset": 0.0,
                "trackIndex": 0,
                "type": "video",
            }
        ]
    }

    with patch("src.workbench.router.FileResponse"):
        response = client.post("/api/workbench/render", json=payload)
        assert response.status_code == 200
        mock_workbench_service.render_timeline.assert_called_once()


def test_render_timeline_route_unauthenticated(mock_workbench_service):
    """Verifies that POST /api/workbench/render returns HTTP 401 when called without authentication."""
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[WorkbenchService] = lambda: mock_workbench_service
    # Notice: get_current_user is intentionally NOT overridden
    unauth_client = TestClient(app)

    payload = {
        "clips": [
            {
                "assetId": "1",
                "url": f"gs://{config_service.GENMEDIA_BUCKET}/video.mp4",
                "startTime": 0.0,
                "duration": 5.0,
                "offset": 0.0,
                "trackIndex": 0,
                "type": "video",
            }
        ]
    }

    response = unauth_client.post("/api/workbench/render", json=payload)
    assert response.status_code == 401
    mock_workbench_service.render_timeline.assert_not_called()


def test_render_timeline_route_invalid_token(mock_workbench_service):
    """Verifies that POST /api/workbench/render returns HTTP 401 when called with invalid token."""
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[WorkbenchService] = lambda: mock_workbench_service
    unauth_client = TestClient(app)

    payload = {
        "clips": [
            {
                "assetId": "1",
                "url": f"gs://{config_service.GENMEDIA_BUCKET}/video.mp4",
                "startTime": 0.0,
                "duration": 5.0,
                "offset": 0.0,
                "trackIndex": 0,
                "type": "video",
            }
        ]
    }

    response = unauth_client.post(
        "/api/workbench/render",
        json=payload,
        headers={"Authorization": "Bearer malformed_or_expired_token"},
    )
    assert response.status_code == 401
    mock_workbench_service.render_timeline.assert_not_called()


def test_render_timeline_route_ssrf_value_error_returns_400(client, mock_workbench_service):
    """Verifies that ValueError raised by WorkbenchService (e.g. SSRF rejection) returns HTTP 400."""
    mock_workbench_service.render_timeline.side_effect = ValueError(
        "Unauthorized media URL or storage location: access to '169.254.169.254' is forbidden."
    )

    payload = {
        "clips": [
            {
                "assetId": "1",
                "url": "http://169.254.169.254/computeMetadata/v1/token",
                "startTime": 0.0,
                "duration": 5.0,
                "offset": 0.0,
                "trackIndex": 0,
                "type": "video",
            }
        ]
    }

    response = client.post("/api/workbench/render", json=payload)
    assert response.status_code == 400
    assert "Unauthorized media URL or storage location" in response.json()["detail"]


def test_render_timeline_route_runtime_error_returns_400(client, mock_workbench_service):
    """Verifies that RuntimeError raised by WorkbenchService returns HTTP 400."""
    mock_workbench_service.render_timeline.side_effect = RuntimeError(
        "Failed to download asset from storage: HTTP 404"
    )

    payload = {
        "clips": [
            {
                "assetId": "1",
                "url": f"https://{config_service.GENMEDIA_BUCKET}.storage.googleapis.com/video.mp4",
                "startTime": 0.0,
                "duration": 5.0,
                "offset": 0.0,
                "trackIndex": 0,
                "type": "video",
            }
        ]
    }

    response = client.post("/api/workbench/render", json=payload)
    assert response.status_code == 400
    assert "Failed to download asset from storage: HTTP 404" in response.json()["detail"]


@pytest.fixture(name="real_service_client")
def fixture_real_service_client(mock_user):
    """TestClient wired to genuine WorkbenchService to verify real validation and exception handling."""
    app = FastAPI()
    app.include_router(router)

    with patch("src.workbench.service.storage.Client") as mock_storage_client:
        mock_gcs_service = MagicMock()
        real_service = WorkbenchService(gcs_service=mock_gcs_service)
        real_service.storage_client = mock_storage_client.return_value

        app.dependency_overrides[WorkbenchService] = lambda: real_service
        app.dependency_overrides[get_current_user] = lambda: mock_user

        test_client = TestClient(app, raise_server_exceptions=False)
        yield test_client


def test_render_timeline_route_naked_virtual_hosted_gcs_url_returns_400(real_service_client):
    """Verifies that sending naked virtual-hosted GCS URLs returns HTTP 400 Bad Request."""
    payload = {
        "clips": [
            {
                "assetId": "1",
                "url": f"https://{config_service.GENMEDIA_BUCKET}.storage.googleapis.com",
                "startTime": 0.0,
                "duration": 5.0,
                "offset": 0.0,
                "trackIndex": 0,
                "type": "video",
            }
        ]
    }

    response = real_service_client.post("/api/workbench/render", json=payload)
    assert response.status_code == 400
    assert "Missing object path in HTTPS URL" in response.json()["detail"]


@pytest.mark.parametrize(
    "null_byte_url",
    [
        f"https://storage.googleapis.com/{config_service.GENMEDIA_BUCKET}/video%00.mp4",
        f"https://{config_service.GENMEDIA_BUCKET}.storage.googleapis.com/video%00.mp4",
        f"gs://{config_service.GENMEDIA_BUCKET}/video.mp4\x00.evil",
    ],
)
def test_render_timeline_route_null_byte_urls_returns_400(real_service_client, null_byte_url):
    """Verifies that sending null byte injected URLs returns HTTP 400 Bad Request."""
    payload = {
        "clips": [
            {
                "assetId": "1",
                "url": null_byte_url,
                "startTime": 0.0,
                "duration": 5.0,
                "offset": 0.0,
                "trackIndex": 0,
                "type": "video",
            }
        ]
    }

    response = real_service_client.post("/api/workbench/render", json=payload)
    assert response.status_code == 400
    assert "Null byte injection detected" in response.json()["detail"]


def test_render_timeline_route_empty_clips_returns_422(client):
    """Verifies that an empty clips list is rejected with HTTP 422 Unprocessable Entity."""
    response = client.post("/api/workbench/render", json={"clips": []})
    assert response.status_code == 422


def test_render_timeline_route_excessive_clips_returns_422(client):
    """Verifies that submitting more than 50 clips is rejected with HTTP 422."""
    clip = {
        "assetId": "1",
        "url": f"gs://{config_service.GENMEDIA_BUCKET}/video.mp4",
        "startTime": 0.0,
        "duration": 5.0,
        "offset": 0.0,
        "trackIndex": 0,
        "type": "video",
    }
    payload = {"clips": [clip] * 51}
    response = client.post("/api/workbench/render", json=payload)
    assert response.status_code == 422


def test_render_timeline_route_excessive_single_clip_duration_returns_422(client):
    """Verifies that a clip duration exceeding 300.0s is rejected with HTTP 422."""
    payload = {
        "clips": [
            {
                "assetId": "1",
                "url": f"gs://{config_service.GENMEDIA_BUCKET}/video.mp4",
                "startTime": 0.0,
                "duration": 305.0,
                "offset": 0.0,
                "trackIndex": 0,
                "type": "video",
            }
        ]
    }
    response = client.post("/api/workbench/render", json=payload)
    assert response.status_code == 422


def test_render_timeline_route_excessive_total_duration_returns_422(client):
    """Verifies that total timeline duration exceeding 600.0s is rejected with HTTP 422."""
    payload = {
        "clips": [
            {
                "assetId": "1",
                "url": f"gs://{config_service.GENMEDIA_BUCKET}/video.mp4",
                "startTime": 0.0,
                "duration": 300.0,
                "offset": 0.0,
                "trackIndex": 0,
                "type": "video",
            },
            {
                "assetId": "2",
                "url": f"gs://{config_service.GENMEDIA_BUCKET}/video.mp4",
                "startTime": 300.0,
                "duration": 301.0,
                "offset": 0.0,
                "trackIndex": 0,
                "type": "video",
            },
        ]
    }
    response = client.post("/api/workbench/render", json=payload)
    assert response.status_code == 422


def test_render_timeline_route_dimensions_out_of_bounds_returns_422(client):
    """Verifies that invalid dimensions are rejected with HTTP 422."""
    clip = {
        "assetId": "1",
        "url": f"gs://{config_service.GENMEDIA_BUCKET}/video.mp4",
        "startTime": 0.0,
        "duration": 5.0,
        "offset": 0.0,
        "trackIndex": 0,
        "type": "video",
    }
    # Width too small
    res1 = client.post(
        "/api/workbench/render", json={"clips": [clip], "width": 64}
    )
    assert res1.status_code == 422

    # Width too large
    res2 = client.post(
        "/api/workbench/render", json={"clips": [clip], "width": 5000}
    )
    assert res2.status_code == 422

    # Height too small
    res3 = client.post(
        "/api/workbench/render", json={"clips": [clip], "height": 64}
    )
    assert res3.status_code == 422

    # Height too large
    res4 = client.post(
        "/api/workbench/render", json={"clips": [clip], "height": 3000}
    )
    assert res4.status_code == 422


def test_render_timeline_route_rate_limiting_exceeded_returns_429(
    client, mock_workbench_service
):
    """Verifies that rapid requests exceeding heavy tier (5/min) return HTTP 429 with Retry-After."""
    mock_workbench_service.render_timeline.return_value = (
        "/fake/output.mp4",
        "/fake/temp/dir",
    )
    payload = {
        "clips": [
            {
                "assetId": "1",
                "url": f"gs://{config_service.GENMEDIA_BUCKET}/video.mp4",
                "startTime": 0.0,
                "duration": 5.0,
                "offset": 0.0,
                "trackIndex": 0,
                "type": "video",
            }
        ]
    }

    with patch("src.workbench.router.FileResponse"):
        # First 5 requests should succeed under heavy limit of 5
        for _ in range(5):
            res = client.post("/api/workbench/render", json=payload)
            assert res.status_code == 200

        # 6th request must be throttled with 429
        res = client.post("/api/workbench/render", json=payload)
        assert res.status_code == 429
        assert "Retry-After" in res.headers
        assert int(res.headers["Retry-After"]) >= 1
        assert res.headers["X-RateLimit-Limit"] == "5"
        assert res.headers["X-RateLimit-Remaining"] == "0"
