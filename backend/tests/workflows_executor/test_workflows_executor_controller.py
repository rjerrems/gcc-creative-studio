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
"""Controller tests for Workflows Executor endpoints verifying authentication and authorization."""

from unittest.mock import AsyncMock

import pytest

from main import app
from src.workflows_executor.workflows_executor_service import (
    WorkflowsExecutorService,
)

GENERATE_TEXT_PAYLOAD = {
    "inputs": {"prompt": "Write a product description"},
    "config": {"model": "gemini-2.0-flash", "temperature": 0.7},
}

GENERATE_IMAGE_PAYLOAD = {
    "workspace_id": 1,
    "inputs": {"prompt": "A stylish summer dress"},
    "config": {
        "model": "imagen-3.0",
        "brand_guidelines": False,
        "aspect_ratio": "1:1",
        "resolution": "1K",
    },
}

EDIT_IMAGE_PAYLOAD = {
    "workspace_id": 1,
    "inputs": {"input_images": 10, "prompt": "Change background to beach"},
    "config": {
        "model": "imagen-3.0",
        "brand_guidelines": False,
        "aspect_ratio": "1:1",
        "resolution": "1K",
    },
}

GENERATE_VIDEO_PAYLOAD = {
    "workspace_id": 1,
    "inputs": {"prompt": "Model walking on a runway"},
    "config": {
        "model": "veo-2.0",
        "brand_guidelines": False,
        "aspect_ratio": "16:9",
        "resolution": "1K",
    },
}

VIRTUAL_TRY_ON_PAYLOAD = {
    "workspace_id": 1,
    "inputs": {"model_image": 20, "top_image": 21},
    "config": {},
}

GENERATE_AUDIO_PAYLOAD = {
    "workspace_id": 1,
    "inputs": {"prompt": "Upbeat store background music"},
    "config": {"model": "lyria-1.0"},
}

ENDPOINTS_AND_PAYLOADS = [
    ("/api/workflows-executor/generate_text", GENERATE_TEXT_PAYLOAD, "generate_text"),
    ("/api/workflows-executor/generate_image", GENERATE_IMAGE_PAYLOAD, "generate_image"),
    ("/api/workflows-executor/edit_image", EDIT_IMAGE_PAYLOAD, "edit_image"),
    ("/api/workflows-executor/generate_video", GENERATE_VIDEO_PAYLOAD, "generate_video"),
    ("/api/workflows-executor/virtual_try_on", VIRTUAL_TRY_ON_PAYLOAD, "virtual_try_on"),
    ("/api/workflows-executor/generate_audio", GENERATE_AUDIO_PAYLOAD, "generate_audio"),
]


@pytest.fixture(name="mock_executor_service")
def fixture_mock_executor_service():
    """Provides a mocked WorkflowsExecutorService."""
    service = AsyncMock(spec=WorkflowsExecutorService)
    service.generate_text = AsyncMock(
        return_value={"generated_text": "Sample generated text"}
    )
    service.generate_image = AsyncMock(
        return_value={"job_id": 101, "status": "completed"}
    )
    service.edit_image = AsyncMock(
        return_value={"job_id": 102, "status": "completed"}
    )
    service.generate_video = AsyncMock(
        return_value={"job_id": 103, "status": "completed"}
    )
    service.virtual_try_on = AsyncMock(
        return_value={"job_id": 104, "status": "completed"}
    )
    service.generate_audio = AsyncMock(
        return_value={"job_id": 105, "status": "completed"}
    )
    return service


# =========================================================================
# 1. Negative Tests: Unauthenticated Access (HTTP 401)
# =========================================================================


@pytest.mark.parametrize("endpoint,payload,method_name", ENDPOINTS_AND_PAYLOADS)
def test_workflows_executor_unauthenticated_rejects(
    unauthenticated_client, mock_executor_service, endpoint, payload, method_name
):
    """Verifies that requests without Authorization header are rejected with HTTP 401."""
    app.dependency_overrides[WorkflowsExecutorService] = lambda: mock_executor_service
    try:
        response = unauthenticated_client.post(endpoint, json=payload)
        assert response.status_code == 401
        method = getattr(mock_executor_service, method_name)
        method.assert_not_called()
    finally:
        app.dependency_overrides.pop(WorkflowsExecutorService, None)


# =========================================================================
# 2. RBAC Tests: Forbidden Role (HTTP 403)
# =========================================================================


@pytest.mark.parametrize("endpoint,payload,method_name", ENDPOINTS_AND_PAYLOADS)
def test_workflows_executor_creator_role_forbidden(
    creator_client, mock_executor_service, endpoint, payload, method_name
):
    """Verifies that users with only CREATOR role are rejected with HTTP 403 Forbidden."""
    app.dependency_overrides[WorkflowsExecutorService] = lambda: mock_executor_service
    try:
        response = creator_client.post(endpoint, json=payload)
        assert response.status_code == 403
        method = getattr(mock_executor_service, method_name)
        method.assert_not_called()
    finally:
        app.dependency_overrides.pop(WorkflowsExecutorService, None)


# =========================================================================
# 3. Positive Tests: Authenticated Access (HTTP 200)
# =========================================================================


@pytest.mark.parametrize("endpoint,payload,method_name", ENDPOINTS_AND_PAYLOADS)
def test_workflows_executor_authenticated_user_success(
    api_client, mock_executor_service, endpoint, payload, method_name
):
    """Verifies that users with USER role can execute workflow endpoints (HTTP 200)."""
    app.dependency_overrides[WorkflowsExecutorService] = lambda: mock_executor_service
    try:
        response = api_client.post(endpoint, json=payload)
        assert response.status_code == 200
        method = getattr(mock_executor_service, method_name)
        method.assert_called_once()
    finally:
        app.dependency_overrides.pop(WorkflowsExecutorService, None)


@pytest.mark.parametrize("endpoint,payload,method_name", ENDPOINTS_AND_PAYLOADS)
def test_workflows_executor_authenticated_workflows_role_success(
    workflows_client, mock_executor_service, endpoint, payload, method_name
):
    """Verifies that service callers with WORKFLOWS role can execute endpoints (HTTP 200)."""
    app.dependency_overrides[WorkflowsExecutorService] = lambda: mock_executor_service
    try:
        response = workflows_client.post(endpoint, json=payload)
        assert response.status_code == 200
        method = getattr(mock_executor_service, method_name)
        method.assert_called_once()
    finally:
        app.dependency_overrides.pop(WorkflowsExecutorService, None)


@pytest.mark.parametrize("endpoint,payload,method_name", ENDPOINTS_AND_PAYLOADS)
def test_workflows_executor_authenticated_admin_role_success(
    admin_client, mock_executor_service, endpoint, payload, method_name
):
    """Verifies that users with ADMIN role can execute endpoints (HTTP 200)."""
    app.dependency_overrides[WorkflowsExecutorService] = lambda: mock_executor_service
    try:
        response = admin_client.post(endpoint, json=payload)
        assert response.status_code == 200
        method = getattr(mock_executor_service, method_name)
        method.assert_called_once()
    finally:
        app.dependency_overrides.pop(WorkflowsExecutorService, None)
