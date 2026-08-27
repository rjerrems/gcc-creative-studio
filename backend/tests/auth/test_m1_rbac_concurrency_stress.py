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
"""Empirical RBAC authorization boundary, downstream header forwarding,
and concurrency stress testing for Milestone 1.

Targets:
1. Role authorization boundaries:
   - Workflows-executor endpoints (6/6): reject CREATOR with 403; allow USER, WORKFLOWS, ADMIN with 200.
   - Workbench render: reject CREATOR and WORKFLOWS with 403; allow USER and ADMIN with 200; reject unauthenticated with 401.
   - Options image-generation: reject CREATOR and WORKFLOWS with 403; allow USER and ADMIN with 200.
2. Downstream header forwarding & credential handling:
   - Verify downstream endpoints receive exact Bearer credentials without stripping or corruption.
   - Verify credentials are never leaked in response payloads or headers.
   - Verify Gemini GenAI client does not receive user Bearer token.
   - Empirically verify logger credential emission in workflows_executor_service.
3. Concurrency and race conditions in auth_guard JIT user creation:
   - Parallel requests for the same new user exhibiting check-then-act TOCTOU collision.
   - Parallel requests for distinct new users.
   - Parallel requests for existing users.
"""

import asyncio
import logging
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from httpx import Response
from sqlalchemy.exc import IntegrityError

from main import app
from src.auth.auth_guard import get_current_user
from src.database import get_db
from src.users.user_model import UserModel, UserRoleEnum
from src.users.user_service import UserService
from src.workbench.service import WorkbenchService
from src.workflows_executor.dto.workflows_executor_dto import (
    GenerateImageRequest,
    GenerateTextRequest,
)
from src.workflows_executor.workflows_executor_service import (
    WorkflowsExecutorService,
)

# -----------------------------------------------------------------------------
# Test Payloads
# -----------------------------------------------------------------------------

GENERATE_TEXT_PAYLOAD = {
    "inputs": {"prompt": "Write high-converting fashion ad copy"},
    "config": {"model": "gemini-2.0-flash", "temperature": 0.7},
}

GENERATE_IMAGE_PAYLOAD = {
    "workspace_id": 1,
    "inputs": {"prompt": "Modern runway summer jacket"},
    "config": {
        "model": "imagen-3.0",
        "brand_guidelines": False,
        "aspect_ratio": "1:1",
        "resolution": "1K",
    },
}

EDIT_IMAGE_PAYLOAD = {
    "workspace_id": 1,
    "inputs": {"input_images": 10, "prompt": "Swap background to city studio"},
    "config": {
        "model": "imagen-3.0",
        "brand_guidelines": False,
        "aspect_ratio": "1:1",
        "resolution": "1K",
    },
}

GENERATE_VIDEO_PAYLOAD = {
    "workspace_id": 1,
    "inputs": {"prompt": "Fashion model walking along boardwalk"},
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
    "inputs": {"prompt": "Ambient runway electronica"},
    "config": {"model": "lyria-1.0"},
}

WORKFLOWS_ENDPOINTS = [
    ("/api/workflows-executor/generate_text", GENERATE_TEXT_PAYLOAD, "generate_text"),
    ("/api/workflows-executor/generate_image", GENERATE_IMAGE_PAYLOAD, "generate_image"),
    ("/api/workflows-executor/edit_image", EDIT_IMAGE_PAYLOAD, "edit_image"),
    ("/api/workflows-executor/generate_video", GENERATE_VIDEO_PAYLOAD, "generate_video"),
    ("/api/workflows-executor/virtual_try_on", VIRTUAL_TRY_ON_PAYLOAD, "virtual_try_on"),
    ("/api/workflows-executor/generate_audio", GENERATE_AUDIO_PAYLOAD, "generate_audio"),
]

WORKBENCH_RENDER_PAYLOAD = {
    "clips": [
        {
            "assetId": "1",
            "url": "gs://test-bucket/clip1.mp4",
            "startTime": 0.0,
            "duration": 4.0,
            "offset": 0.0,
            "trackIndex": 0,
            "type": "video",
        }
    ]
}


# -----------------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def reset_app_dependencies():
    """Ensures dependency overrides are clean between tests."""
    yield
    app.dependency_overrides.clear()


@pytest.fixture
def mock_workflows_service():
    """Mock WorkflowsExecutorService returning valid responses."""
    svc = AsyncMock(spec=WorkflowsExecutorService)
    svc.generate_text = AsyncMock(return_value={"generated_text": "Sample text"})
    svc.generate_image = AsyncMock(return_value={"generated_image": 101})
    svc.edit_image = AsyncMock(return_value={"edited_image": 102})
    svc.generate_video = AsyncMock(return_value={"generated_video": 103})
    svc.virtual_try_on = AsyncMock(return_value={"generated_image": 104})
    svc.generate_audio = AsyncMock(return_value={"generated_audio": 105})
    return svc


@pytest.fixture
def client_for_role(db_session_mock):
    """Factory creating TestClient for any given list of roles."""
    def _create(roles: list[UserRoleEnum] | list[str]):
        user = UserModel(
            id=99,
            email="test_user@theiconic.com.au",
            roles=roles,
            name="Test User",
        )
        app.dependency_overrides[get_current_user] = lambda: user
        app.dependency_overrides[get_db] = lambda: db_session_mock
        return TestClient(app)
    return _create


# =============================================================================
# PART 1: RBAC AUTHORIZATION BOUNDARY TESTS
# =============================================================================

class TestWorkflowsExecutorRbacBoundaries:
    """Stress-test role permissions across all 6 workflows-executor endpoints."""

    @pytest.mark.parametrize("endpoint,payload,method", WORKFLOWS_ENDPOINTS)
    def test_creator_role_strictly_forbidden_403(
        self, client_for_role, mock_workflows_service, endpoint, payload, method
    ):
        """UserRoleEnum.CREATOR MUST be rejected with HTTP 403 Forbidden."""
        app.dependency_overrides[WorkflowsExecutorService] = lambda: mock_workflows_service
        client = client_for_role([UserRoleEnum.CREATOR])

        response = client.post(endpoint, json=payload)
        assert response.status_code == 403
        assert "not have sufficient permissions" in response.json()["detail"]
        getattr(mock_workflows_service, method).assert_not_called()

    @pytest.mark.parametrize("endpoint,payload,method", WORKFLOWS_ENDPOINTS)
    def test_user_role_permitted_200(
        self, client_for_role, mock_workflows_service, endpoint, payload, method
    ):
        """UserRoleEnum.USER MUST be permitted with HTTP 200 OK."""
        app.dependency_overrides[WorkflowsExecutorService] = lambda: mock_workflows_service
        client = client_for_role([UserRoleEnum.USER])

        response = client.post(endpoint, json=payload)
        assert response.status_code == 200
        getattr(mock_workflows_service, method).assert_called_once()

    @pytest.mark.parametrize("endpoint,payload,method", WORKFLOWS_ENDPOINTS)
    def test_workflows_role_permitted_200(
        self, client_for_role, mock_workflows_service, endpoint, payload, method
    ):
        """UserRoleEnum.WORKFLOWS service role MUST be permitted with HTTP 200 OK."""
        app.dependency_overrides[WorkflowsExecutorService] = lambda: mock_workflows_service
        client = client_for_role([UserRoleEnum.WORKFLOWS])

        response = client.post(endpoint, json=payload)
        assert response.status_code == 200
        getattr(mock_workflows_service, method).assert_called_once()

    @pytest.mark.parametrize("endpoint,payload,method", WORKFLOWS_ENDPOINTS)
    def test_admin_role_permitted_200(
        self, client_for_role, mock_workflows_service, endpoint, payload, method
    ):
        """UserRoleEnum.ADMIN MUST be permitted with HTTP 200 OK."""
        app.dependency_overrides[WorkflowsExecutorService] = lambda: mock_workflows_service
        client = client_for_role([UserRoleEnum.ADMIN])

        response = client.post(endpoint, json=payload)
        assert response.status_code == 200
        getattr(mock_workflows_service, method).assert_called_once()

    @pytest.mark.parametrize("endpoint,payload,method", WORKFLOWS_ENDPOINTS)
    def test_multi_role_creator_plus_user_permitted_200(
        self, client_for_role, mock_workflows_service, endpoint, payload, method
    ):
        """A user holding both CREATOR and USER roles MUST be permitted with HTTP 200."""
        app.dependency_overrides[WorkflowsExecutorService] = lambda: mock_workflows_service
        client = client_for_role([UserRoleEnum.CREATOR, UserRoleEnum.USER])

        response = client.post(endpoint, json=payload)
        assert response.status_code == 200
        getattr(mock_workflows_service, method).assert_called_once()


class TestWorkbenchRenderRbacBoundaries:
    """Stress-test role permissions for POST /api/workbench/render."""

    @pytest.fixture
    def mock_workbench_service(self):
        svc = AsyncMock(spec=WorkbenchService)
        svc.render_timeline = AsyncMock(return_value=("/tmp/out.mp4", "/tmp/tempdir"))
        return svc

    def test_workbench_render_creator_rejected_403(
        self, client_for_role, mock_workbench_service
    ):
        """UserRoleEnum.CREATOR MUST be rejected with HTTP 403 Forbidden on workbench/render."""
        app.dependency_overrides[WorkbenchService] = lambda: mock_workbench_service
        client = client_for_role([UserRoleEnum.CREATOR])

        with patch("src.workbench.router.FileResponse"):
            response = client.post("/api/workbench/render", json=WORKBENCH_RENDER_PAYLOAD)
            assert response.status_code == 403
            mock_workbench_service.render_timeline.assert_not_called()

    def test_workbench_render_workflows_role_rejected_403(
        self, client_for_role, mock_workbench_service
    ):
        """UserRoleEnum.WORKFLOWS MUST be rejected with HTTP 403 Forbidden on workbench/render."""
        app.dependency_overrides[WorkbenchService] = lambda: mock_workbench_service
        client = client_for_role([UserRoleEnum.WORKFLOWS])

        with patch("src.workbench.router.FileResponse"):
            response = client.post("/api/workbench/render", json=WORKBENCH_RENDER_PAYLOAD)
            assert response.status_code == 403
            mock_workbench_service.render_timeline.assert_not_called()

    def test_workbench_render_creator_and_workflows_combo_rejected_403(
        self, client_for_role, mock_workbench_service
    ):
        """User with [CREATOR, WORKFLOWS] MUST be rejected with HTTP 403 on workbench/render."""
        app.dependency_overrides[WorkbenchService] = lambda: mock_workbench_service
        client = client_for_role([UserRoleEnum.CREATOR, UserRoleEnum.WORKFLOWS])

        with patch("src.workbench.router.FileResponse"):
            response = client.post("/api/workbench/render", json=WORKBENCH_RENDER_PAYLOAD)
            assert response.status_code == 403
            mock_workbench_service.render_timeline.assert_not_called()

    def test_workbench_render_user_allowed_200(
        self, client_for_role, mock_workbench_service
    ):
        """UserRoleEnum.USER MUST be allowed with HTTP 200 on workbench/render."""
        app.dependency_overrides[WorkbenchService] = lambda: mock_workbench_service
        client = client_for_role([UserRoleEnum.USER])

        with patch("src.workbench.router.FileResponse") as mock_file_resp:
            mock_file_resp.return_value = Response(200)
            response = client.post("/api/workbench/render", json=WORKBENCH_RENDER_PAYLOAD)
            assert response.status_code == 200
            mock_workbench_service.render_timeline.assert_called_once()

    def test_workbench_render_admin_allowed_200(
        self, client_for_role, mock_workbench_service
    ):
        """UserRoleEnum.ADMIN MUST be allowed with HTTP 200 on workbench/render."""
        app.dependency_overrides[WorkbenchService] = lambda: mock_workbench_service
        client = client_for_role([UserRoleEnum.ADMIN])

        with patch("src.workbench.router.FileResponse") as mock_file_resp:
            mock_file_resp.return_value = Response(200)
            response = client.post("/api/workbench/render", json=WORKBENCH_RENDER_PAYLOAD)
            assert response.status_code == 200
            mock_workbench_service.render_timeline.assert_called_once()

    def test_workbench_render_unauthenticated_rejected_401(
        self, unauthenticated_client, mock_workbench_service
    ):
        """Unauthenticated requests to workbench/render MUST return HTTP 401."""
        app.dependency_overrides[WorkbenchService] = lambda: mock_workbench_service
        response = unauthenticated_client.post("/api/workbench/render", json=WORKBENCH_RENDER_PAYLOAD)
        assert response.status_code == 401
        mock_workbench_service.render_timeline.assert_not_called()


class TestGenerationOptionsRbacBoundaries:
    """Stress-test role permissions for GET /api/options/image-generation."""

    def test_generation_options_creator_rejected_403(self, client_for_role):
        client = client_for_role([UserRoleEnum.CREATOR])
        response = client.get("/api/options/image-generation")
        assert response.status_code == 403

    def test_generation_options_workflows_rejected_403(self, client_for_role):
        client = client_for_role([UserRoleEnum.WORKFLOWS])
        response = client.get("/api/options/image-generation")
        assert response.status_code == 403

    def test_generation_options_user_allowed_200(self, client_for_role):
        client = client_for_role([UserRoleEnum.USER])
        response = client.get("/api/options/image-generation")
        assert response.status_code == 200

    def test_generation_options_admin_allowed_200(self, client_for_role):
        client = client_for_role([UserRoleEnum.ADMIN])
        response = client.get("/api/options/image-generation")
        assert response.status_code == 200


# =============================================================================
# PART 2: DOWNSTREAM HEADER FORWARDING & CREDENTIAL HANDLING
# =============================================================================

class TestDownstreamHeaderForwarding:
    """Empirically test downstream header forwarding and credential isolation."""

    @pytest.mark.anyio
    async def test_workflows_service_forwards_authorization_header_generate_image(self):
        """Verify generate_image forwards exact Authorization header to downstream endpoints."""
        service = WorkflowsExecutorService()
        token = "Bearer eyJhbGciOiJSUzI1NiIsImtpZCI6InRlc3QifQ.test_token_content"

        mock_post_resp = MagicMock()
        mock_post_resp.status_code = 200
        mock_post_resp.json.return_value = {"id": 888}

        mock_poll_resp = MagicMock()
        mock_poll_resp.status_code = 200
        mock_poll_resp.json.return_value = {"status": "completed"}

        with patch.object(service.rest_client, "post", new_callable=AsyncMock) as mock_post:
            mock_post.return_value = mock_post_resp
            with patch.object(service.rest_client, "get", new_callable=AsyncMock) as mock_get:
                mock_get.return_value = mock_poll_resp
                with patch("asyncio.sleep", AsyncMock()):
                    req = GenerateImageRequest(**GENERATE_IMAGE_PAYLOAD)
                    result = await service.generate_image(req, authorization=token)

                    assert result == {"generated_image": 888}
                    # Check post call headers
                    assert mock_post.called
                    post_call_headers = mock_post.call_args.kwargs.get("headers", {})
                    assert post_call_headers.get("Authorization") == token

                    # Check poll get call headers
                    assert mock_get.called
                    get_call_headers = mock_get.call_args.kwargs.get("headers", {})
                    assert get_call_headers.get("Authorization") == token

    @pytest.mark.anyio
    async def test_workflows_service_empty_authorization_header_when_none(self):
        """When authorization is None, empty dict is sent (not {'Authorization': None})."""
        service = WorkflowsExecutorService()

        mock_post_resp = MagicMock()
        mock_post_resp.status_code = 200
        mock_post_resp.json.return_value = {"id": 889}

        mock_poll_resp = MagicMock()
        mock_poll_resp.status_code = 200
        mock_poll_resp.json.return_value = {"status": "completed"}

        with patch.object(service.rest_client, "post", new_callable=AsyncMock) as mock_post:
            mock_post.return_value = mock_post_resp
            with patch.object(service.rest_client, "get", new_callable=AsyncMock) as mock_get:
                mock_get.return_value = mock_poll_resp
                with patch("asyncio.sleep", AsyncMock()):
                    req = GenerateImageRequest(**GENERATE_IMAGE_PAYLOAD)
                    await service.generate_image(req, authorization=None)

                    post_call_headers = mock_post.call_args.kwargs.get("headers", {})
                    assert "Authorization" not in post_call_headers

    @pytest.mark.anyio
    async def test_workflows_service_forwards_authorization_generate_text_media_parts(self):
        """In generate_text, verify authorization is forwarded to internal media resolvers."""
        service = WorkflowsExecutorService()
        token = "Bearer secure_workflows_token_999"

        # Mock media response
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "gcsUris": ["gs://test-bucket/img1.png"],
            "mimeType": "image/png",
        }

        with patch.object(service.rest_client, "get", new_callable=AsyncMock) as mock_get:
            mock_get.return_value = mock_resp
            with patch.object(service.genai_client.models, "generate_content_stream") as mock_stream:
                chunk = MagicMock()
                chunk.text = "Generated copy"
                mock_stream.return_value = [chunk]

                req = GenerateTextRequest(
                    inputs={"prompt": "test prompt", "input_images": [123]},
                    config={"model": "gemini-2.0-flash", "temperature": 0.5},
                )
                res = await service.generate_text(req, authorization=token)

                assert res == {"generated_text": "Generated copy"}
                # Verify internal gallery call received the token
                assert mock_get.called
                assert mock_get.call_args.kwargs["headers"]["Authorization"] == token

                # Verify Gemini GenAI client call did NOT receive the user's bearer token
                stream_kwargs = mock_stream.call_args.kwargs
                assert "authorization" not in stream_kwargs
                assert token not in str(stream_kwargs)

    def test_response_payload_does_not_leak_authorization_token(
        self, client_for_role, mock_workflows_service
    ):
        """Verify that outgoing HTTP responses across all workflows endpoints do not echo Bearer token."""
        app.dependency_overrides[WorkflowsExecutorService] = lambda: mock_workflows_service
        client = client_for_role([UserRoleEnum.USER])
        test_secret_token = "Bearer secret_bearer_token_should_never_leak_in_body_98765"

        for endpoint, payload, _ in WORKFLOWS_ENDPOINTS:
            response = client.post(
                endpoint,
                json=payload,
                headers={"Authorization": test_secret_token},
            )
            assert response.status_code == 200
            # Ensure the secret token is not in response body or headers
            assert "secret_bearer_token" not in response.text
            for header_name, header_val in response.headers.items():
                assert "secret_bearer_token" not in header_val

    def test_workflows_service_logs_authorization_header_empirical_finding(self, caplog):
        """Empirical verification of secret logging in workflows_executor_service.py.

        This documents the empirical finding that raw Authorization header is currently
        emitted into standard logger output in WorkflowsExecutorService.generate_text,
        confirming the necessity of Milestone 2 Feature F9 (Secret Log Sanitization).
        """
        service = WorkflowsExecutorService()
        token = "Bearer sensitive_token_to_detect_logging"

        with caplog.at_level(logging.INFO):
            with patch.object(service.genai_client.models, "generate_content_stream") as mock_stream:
                chunk = MagicMock()
                chunk.text = "Sample output"
                mock_stream.return_value = [chunk]

                req = GenerateTextRequest(**GENERATE_TEXT_PAYLOAD)
                asyncio.run(service.generate_text(req, authorization=token))

        # Check if raw token was logged
        token_was_logged = any(token in record.message for record in caplog.records)
        assert not token_was_logged, "Raw authorization token must not be logged (sanitized per Feature F9)"


# =============================================================================
# PART 3: CONCURRENCY & RACE CONDITION STRESS TESTING IN JIT USER CREATION
# =============================================================================

class ConcurrentFakeUserRepository:
    """Thread-safe / asyncio-safe in-memory database simulation honoring the unique email constraint.

    Simulates the exact behavior of SQLAlchemy and PostgreSQL:
    - `get_by_email` executes a SELECT query.
    - `create` executes an INSERT and COMMIT with a unique constraint check.
    - An artificial asyncio.sleep yield simulates the network roundtrip / query latency
      window where TOCTOU (check-then-act) race conditions manifest.
    """

    def __init__(self, query_delay: float = 0.01):
        self.users: dict[str, UserModel] = {}
        self.next_id = 1
        self.query_delay = query_delay
        self.total_selects = 0
        self.total_inserts = 0
        self.integrity_errors = 0

    async def get_by_email(self, email: str) -> UserModel | None:
        self.total_selects += 1
        # Simulate async DB read latency
        await asyncio.sleep(self.query_delay)
        return self.users.get(email.lower())

    async def create(self, user_data: dict[str, Any]) -> UserModel:
        self.total_inserts += 1
        # Simulate async DB write & commit latency
        await asyncio.sleep(self.query_delay)
        email_key = user_data["email"].lower()

        # Unique constraint violation check
        if email_key in self.users:
            self.integrity_errors += 1
            raise IntegrityError(
                statement="INSERT INTO users (email, ...) VALUES (...) RETURNING users.id",
                params=user_data,
                orig=Exception("duplicate key value violates unique constraint 'uq_users_email'"),
            )

        new_user = UserModel(
            id=self.next_id,
            email=user_data["email"],
            roles=user_data.get("roles", [UserRoleEnum.USER]),
            name=user_data.get("name", ""),
            picture=user_data.get("picture", ""),
        )
        self.next_id += 1
        self.users[email_key] = new_user
        return new_user

    async def update(self, user_id: int, update_data: dict[str, Any]) -> UserModel | None:
        await asyncio.sleep(self.query_delay)
        for user in self.users.values():
            if user.id == user_id:
                for k, v in update_data.items():
                    setattr(user, k, v)
                return user
        return None


class TestJitUserCreationConcurrency:
    """Empirical concurrency stress-testing on JIT user creation in auth_guard and UserService."""

    @pytest.mark.anyio
    async def test_parallel_requests_same_new_user_exposes_integrity_race_condition(self):
        """Demonstrates that parallel requests for the SAME new user collide on unique constraint.

        When N parallel requests for an un-provisioned user arrive simultaneously:
        1. All N requests call get_by_email() concurrently before any has committed.
        2. All N requests receive None.
        3. All N requests invoke create().
        4. Exactly 1 request successfully commits.
        5. The remaining N-1 requests raise IntegrityError!
        Because create_user_if_not_exists lacks an ON CONFLICT clause, table lock,
        or IntegrityError retry catch, these concurrent requests fail.
        """
        fake_repo = ConcurrentFakeUserRepository(query_delay=0.005)
        user_service = UserService(user_repo=fake_repo)  # type: ignore

        concurrency_count = 10
        email = "newbie_parallel@theiconic.com.au"
        name = "Parallel User"

        results = []
        errors = []

        async def worker():
            try:
                user = await user_service.create_user_if_not_exists(
                    email=email,
                    name=name,
                    picture="",
                )
                results.append(user)
            except IntegrityError as e:
                errors.append(e)

        # Launch 10 concurrent creation attempts simultaneously
        await asyncio.gather(*(worker() for _ in range(concurrency_count)))

        # Exactly 1 succeeds, and concurrency_count - 1 raise IntegrityError
        assert len(results) == 1, f"Expected exactly 1 successful creation, got {len(results)}"
        assert len(errors) == concurrency_count - 1, (
            f"Expected {concurrency_count - 1} IntegrityErrors, got {len(errors)}"
        )
        assert fake_repo.integrity_errors == concurrency_count - 1
        assert len(fake_repo.users) == 1
        assert fake_repo.users[email].id == 1

    @pytest.mark.anyio
    async def test_parallel_requests_distinct_users_succeed_completely(self):
        """When parallel requests arrive for DISTINCT users, all succeed with zero errors."""
        fake_repo = ConcurrentFakeUserRepository(query_delay=0.005)
        user_service = UserService(user_repo=fake_repo)  # type: ignore

        concurrency_count = 25
        results = []
        errors = []

        async def worker(idx: int):
            try:
                user = await user_service.create_user_if_not_exists(
                    email=f"user_{idx}@theiconic.com.au",
                    name=f"User {idx}",
                    picture="",
                )
                results.append(user)
            except Exception as e:
                errors.append(e)

        await asyncio.gather(*(worker(i) for i in range(concurrency_count)))

        assert len(errors) == 0, f"Expected 0 errors, got {len(errors)}"
        assert len(results) == concurrency_count
        assert len(fake_repo.users) == concurrency_count
        assert fake_repo.integrity_errors == 0

    @pytest.mark.anyio
    async def test_parallel_requests_existing_user_succeed_completely(self):
        """When parallel requests arrive for an ALREADY EXISTING user, all succeed concurrently."""
        fake_repo = ConcurrentFakeUserRepository(query_delay=0.005)
        # Pre-seed user
        email = "existing@theiconic.com.au"
        fake_repo.users[email] = UserModel(
            id=1, email=email, roles=[UserRoleEnum.USER], name="Existing User"
        )
        user_service = UserService(user_repo=fake_repo)  # type: ignore

        concurrency_count = 20
        results = []
        errors = []

        async def worker():
            try:
                user = await user_service.create_user_if_not_exists(
                    email=email,
                    name="Existing User",
                    picture="",
                )
                results.append(user)
            except Exception as e:
                errors.append(e)

        await asyncio.gather(*(worker() for _ in range(concurrency_count)))

        assert len(errors) == 0
        assert len(results) == concurrency_count
        assert fake_repo.total_inserts == 0  # No inserts attempted
        assert all(u.email == email for u in results)

    @pytest.mark.anyio
    async def test_get_current_user_handles_concurrency_error_by_raising_500(self):
        """Empirically verify how auth_guard.get_current_user behaves when IntegrityError occurs.

        In get_current_user (lines 176-185), unhandled exceptions from user_service
        fall through to `except Exception as e: raise HTTPException(500, ...)`.
        This verifies that a concurrent race collision manifests as HTTP 500 to the client.
        """
        mock_user_service = AsyncMock(spec=UserService)
        mock_user_service.create_user_if_not_exists.side_effect = IntegrityError(
            statement="INSERT", params={}, orig=Exception("duplicate key")
        )

        with patch("src.auth.auth_guard.auth.verify_id_token") as mock_verify:
            mock_verify.return_value = {
                "email": "collision@theiconic.com.au",
                "name": "Collision User",
            }
            with pytest.raises(HTTPException) as exc_info:
                await get_current_user(
                    token="valid_test_token",
                    user_service=mock_user_service,
                )

            assert exc_info.value.status_code == 500
            assert "unexpected error occurred during authentication" in exc_info.value.detail
