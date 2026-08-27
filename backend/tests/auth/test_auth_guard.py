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

from unittest.mock import AsyncMock, patch

import google.auth.exceptions
from firebase_admin import auth
import pytest
from fastapi import HTTPException

from src.auth.auth_guard import RoleChecker, get_current_user
from src.config.config_service import config_service
from src.users.user_model import UserModel, UserRoleEnum


@pytest.fixture(autouse=True)
def reset_config_service():
    original_env = config_service.ENVIRONMENT
    original_orgs = config_service.ALLOWED_ORGS_STR
    yield
    config_service.ENVIRONMENT = original_env
    config_service.ALLOWED_ORGS_STR = original_orgs


@pytest.fixture(name="mock_user_service")
def fixture_mock_user_service():
    service = AsyncMock()
    # Mock create_user_if_not_exists to return a user
    service.create_user_if_not_exists.return_value = UserModel(
        id=1,
        email="test@example.com",
        roles=["user"],
        name="Test User",
    )
    return service


class TestGetCurrentUser:
    """Tests for get_current_user dependency."""

    @pytest.mark.anyio
    @patch("src.auth.auth_guard.auth.verify_id_token")
    async def test_get_current_user_local_success(
        self, mock_verify, mock_user_service
    ):
        # Setup: Local environment
        config_service.ENVIRONMENT = "local"
        config_service.ALLOWED_ORGS_STR = ""

        # Mock token verification
        mock_verify.return_value = {
            "email": "test@example.com",
            "name": "Test User",
            "picture": "http://example.com/pic.jpg",
            "hd": "example.com",
        }

        user = await get_current_user(
            token="valid_token",
            user_service=mock_user_service,
        )

        assert user.email == "test@example.com"
        assert user.name == "Test User"
        mock_user_service.create_user_if_not_exists.assert_called_once_with(
            email="test@example.com",
            name="Test User",
            picture="http://example.com/pic.jpg",
        )

    @pytest.mark.anyio
    @patch("src.auth.auth_guard.auth.verify_id_token")
    async def test_get_current_user_no_email(
        self, mock_verify, mock_user_service
    ):
        config_service.ENVIRONMENT = "local"
        mock_verify.return_value = {"name": "Test User"}  # Missing email

        with pytest.raises(HTTPException) as exc_info:
            await get_current_user(
                token="valid_token", user_service=mock_user_service
            )

        assert exc_info.value.status_code == 403
        assert "User identity could not be confirmed" in exc_info.value.detail

    @pytest.mark.anyio
    @patch("src.auth.auth_guard.auth.verify_id_token")
    async def test_get_current_user_allowed_orgs_fail(
        self,
        mock_verify,
        mock_user_service,
    ):
        config_service.ENVIRONMENT = "local"
        config_service.ALLOWED_ORGS_STR = "allowed.com"

        mock_verify.return_value = {
            "email": "test@example.com",
            "name": "Test User",
            "hd": "forbidden.com",
        }

        with pytest.raises(HTTPException) as exc_info:
            await get_current_user(
                token="valid_token", user_service=mock_user_service
            )

        assert exc_info.value.status_code == 401
        assert "not part of an allowed organization" in exc_info.value.detail

    # =====================================================================
    # Production OIDC Token Verification & Error Normalization (Feature F5)
    # =====================================================================

    @pytest.mark.anyio
    @patch("src.auth.auth_guard.id_token.verify_oauth2_token")
    async def test_get_current_user_production_success(
        self, mock_verify, mock_user_service
    ):
        """Verifies successful OIDC token verification in production mode."""
        config_service.ENVIRONMENT = "production"
        config_service.GOOGLE_TOKEN_AUDIENCE = "test-audience-client-id"
        config_service.ALLOWED_ORGS_STR = "theiconic.com.au"

        mock_verify.return_value = {
            "email": "employee@theiconic.com.au",
            "name": "The Iconic Employee",
            "picture": "http://example.com/iconic.jpg",
            "hd": "theiconic.com.au",
        }

        user = await get_current_user(
            token="valid_oidc_token",
            user_service=mock_user_service,
        )

        assert user.email == "test@example.com"
        mock_user_service.create_user_if_not_exists.assert_called_once_with(
            email="employee@theiconic.com.au",
            name="The Iconic Employee",
            picture="http://example.com/iconic.jpg",
        )

    @pytest.mark.anyio
    @patch("src.auth.auth_guard.id_token.verify_oauth2_token")
    async def test_get_current_user_production_expired_token_returns_401(
        self, mock_verify, mock_user_service
    ):
        """Verifies that expired OIDC token raising ValueError returns HTTP 401 with WWW-Authenticate header."""
        config_service.ENVIRONMENT = "production"
        config_service.GOOGLE_TOKEN_AUDIENCE = "test-audience"
        config_service.ALLOWED_ORGS_STR = "theiconic.com.au"

        mock_verify.side_effect = ValueError("Token used too early or expired.")

        with pytest.raises(HTTPException) as exc_info:
            await get_current_user(
                token="expired_token",
                user_service=mock_user_service,
            )

        assert exc_info.value.status_code == 401
        assert "Invalid or expired authentication token" in exc_info.value.detail
        assert exc_info.value.headers.get("WWW-Authenticate") == "Bearer"
        mock_user_service.create_user_if_not_exists.assert_not_called()

    @pytest.mark.anyio
    @patch("src.auth.auth_guard.id_token.verify_oauth2_token")
    async def test_get_current_user_production_google_auth_error_returns_401(
        self, mock_verify, mock_user_service
    ):
        """Verifies that GoogleAuthError in production returns HTTP 401."""
        config_service.ENVIRONMENT = "production"
        config_service.GOOGLE_TOKEN_AUDIENCE = "test-audience"
        config_service.ALLOWED_ORGS_STR = "theiconic.com.au"

        mock_verify.side_effect = google.auth.exceptions.GoogleAuthError("Malformed token.")

        with pytest.raises(HTTPException) as exc_info:
            await get_current_user(
                token="malformed_token",
                user_service=mock_user_service,
            )

        assert exc_info.value.status_code == 401
        assert "Invalid or expired authentication token" in exc_info.value.detail
        assert exc_info.value.headers.get("WWW-Authenticate") == "Bearer"
        mock_user_service.create_user_if_not_exists.assert_not_called()

    @pytest.mark.anyio
    @patch("src.auth.auth_guard.auth.verify_id_token")
    async def test_get_current_user_local_expired_token_no_unbound_error(
        self, mock_verify, mock_user_service
    ):
        """Verifies that ExpiredIdTokenError in local mode returns 401 without UnboundLocalError on email."""
        config_service.ENVIRONMENT = "local"
        mock_verify.side_effect = auth.ExpiredIdTokenError("Token expired", None)

        with pytest.raises(HTTPException) as exc_info:
            await get_current_user(
                token="expired_local_token",
                user_service=mock_user_service,
            )

        assert exc_info.value.status_code == 401
        assert "Invalid or expired authentication token" in exc_info.value.detail
        assert exc_info.value.headers.get("WWW-Authenticate") == "Bearer"

    @pytest.mark.anyio
    @patch("src.auth.auth_guard.auth.verify_id_token")
    async def test_get_current_user_local_invalid_token_no_unbound_error(
        self, mock_verify, mock_user_service
    ):
        """Verifies that InvalidIdTokenError in local mode returns 401 without UnboundLocalError on email."""
        config_service.ENVIRONMENT = "local"
        mock_verify.side_effect = auth.InvalidIdTokenError("Token signature invalid")

        with pytest.raises(HTTPException) as exc_info:
            await get_current_user(
                token="invalid_local_token",
                user_service=mock_user_service,
            )

        assert exc_info.value.status_code == 401
        assert "Invalid or expired authentication token" in exc_info.value.detail
        assert exc_info.value.headers.get("WWW-Authenticate") == "Bearer"

    # =====================================================================
    # Fail-Closed Enterprise Domain Restrictions (Feature F4)
    # =====================================================================

    @pytest.mark.anyio
    @patch("src.auth.auth_guard.id_token.verify_oauth2_token")
    async def test_get_current_user_deployed_empty_orgs_fails_closed(
        self, mock_verify, mock_user_service
    ):
        """Verifies that unconfigured/empty ALLOWED_ORGS in development fails closed (403)."""
        config_service.ENVIRONMENT = "development"
        config_service.ALLOWED_ORGS_STR = ""  # Empty allowlist

        mock_verify.return_value = {
            "email": "attacker@external.com",
            "name": "External Attacker",
            "hd": "external.com",
        }

        with pytest.raises(HTTPException) as exc_info:
            await get_current_user(
                token="valid_google_token_unconfigured_org",
                user_service=mock_user_service,
            )

        assert exc_info.value.status_code == 403
        assert "Enterprise domain allowlist is not configured" in exc_info.value.detail
        mock_user_service.create_user_if_not_exists.assert_not_called()

    @pytest.mark.anyio
    @patch("src.auth.auth_guard.id_token.verify_oauth2_token")
    async def test_get_current_user_production_unauthorized_domain_rejects(
        self, mock_verify, mock_user_service
    ):
        """Verifies that user from non-allowlisted domain is rejected with 401."""
        config_service.ENVIRONMENT = "production"
        config_service.ALLOWED_ORGS_STR = "theiconic.com.au"

        mock_verify.return_value = {
            "email": "intruder@gmail.com",
            "name": "Intruder",
            "hd": "gmail.com",
        }

        with pytest.raises(HTTPException) as exc_info:
            await get_current_user(
                token="valid_token_wrong_domain",
                user_service=mock_user_service,
            )

        assert exc_info.value.status_code == 401
        assert "not part of an allowed organization" in exc_info.value.detail
        mock_user_service.create_user_if_not_exists.assert_not_called()

    @pytest.mark.anyio
    @patch("src.auth.auth_guard.id_token.verify_oauth2_token")
    async def test_get_current_user_allowed_email_domain_no_hd(
        self, mock_verify, mock_user_service
    ):
        """Verifies user with matching email domain but missing hd claim is admitted."""
        config_service.ENVIRONMENT = "production"
        config_service.ALLOWED_ORGS_STR = "theiconic.com.au"
        mock_verify.return_value = {
            "email": "employee@theiconic.com.au",
            "name": "Iconic Employee",
            "picture": "http://example.com/iconic.jpg",
            # No 'hd' claim in token
        }

        user = await get_current_user(
            token="valid_token", user_service=mock_user_service
        )
        assert user.email == "test@example.com"
        mock_user_service.create_user_if_not_exists.assert_called_once_with(
            email="employee@theiconic.com.au",
            name="Iconic Employee",
            picture="http://example.com/iconic.jpg",
        )

    @pytest.mark.anyio
    @patch("src.auth.auth_guard.id_token.verify_oauth2_token")
    async def test_get_current_user_production_missing_hd_unauthorized_email_rejects(
        self, mock_verify, mock_user_service
    ):
        """Verifies that token without hd claim but unauthorized email domain is rejected."""
        config_service.ENVIRONMENT = "production"
        config_service.ALLOWED_ORGS_STR = "theiconic.com.au"

        mock_verify.return_value = {
            "email": "intruder@unauthorized-corp.com",
            "name": "Intruder Corp",
            "hd": None,
        }

        with pytest.raises(HTTPException) as exc_info:
            await get_current_user(
                token="valid_token_no_hd",
                user_service=mock_user_service,
            )

        assert exc_info.value.status_code == 401
        assert "not part of an allowed organization" in exc_info.value.detail
        mock_user_service.create_user_if_not_exists.assert_not_called()


class TestRoleChecker:
    """Tests for RoleChecker class."""

    def test_role_checker_authorized(self):
        checker = RoleChecker(allowed_roles=[UserRoleEnum.ADMIN])
        user = UserModel(
            id=1,
            email="admin@example.com",
            roles=["admin"],
            name="Admin User",
        )

        # Should not raise exception
        checker(user=user)

    def test_role_checker_forbidden(self):
        checker = RoleChecker(allowed_roles=[UserRoleEnum.ADMIN])
        user = UserModel(
            id=1,
            email="user@example.com",
            roles=["user"],
            name="Regular User",
        )

        with pytest.raises(HTTPException) as exc_info:
            checker(user=user)

        assert exc_info.value.status_code == 403
        assert "do not have sufficient permissions" in exc_info.value.detail

    def test_role_checker_workflows_role_allowed(self):
        """Verifies RoleChecker allowing WORKFLOWS role."""
        checker = RoleChecker(
            allowed_roles=[
                UserRoleEnum.USER,
                UserRoleEnum.WORKFLOWS,
                UserRoleEnum.ADMIN,
            ]
        )
        user = UserModel(
            id=4,
            email="service@workflows.internal",
            roles=[UserRoleEnum.WORKFLOWS],
            name="Workflow Service",
        )
        checker(user=user)

    def test_role_checker_creator_role_forbidden_on_workflows(self):
        """Verifies RoleChecker rejects CREATOR on workflows executor endpoints."""
        checker = RoleChecker(
            allowed_roles=[
                UserRoleEnum.USER,
                UserRoleEnum.WORKFLOWS,
                UserRoleEnum.ADMIN,
            ]
        )
        user = UserModel(
            id=5,
            email="creator@example.com",
            roles=[UserRoleEnum.CREATOR],
            name="Creator Only",
        )
        with pytest.raises(HTTPException) as exc_info:
            checker(user=user)

        assert exc_info.value.status_code == 403
