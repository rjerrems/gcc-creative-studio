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
"""Conftest for Dual-Track Opaque-Box E2E Test Suite.

Provides standardized enterprise fixtures, mock external dependencies,
isolated test clients, and contract validation utilities.
"""

import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

# Ensure backend root is on sys.path
BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
REPO_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import google.auth
mock_creds = MagicMock()
mock_creds.universe_domain = "googleapis.com"
google.auth.default = MagicMock(return_value=(mock_creds, "dummy-project-id"))

from google.cloud import storage
storage.Client = MagicMock()

from main import app
from src.auth.auth_guard import get_current_user
from src.database import get_db
from src.users.user_model import UserModel, UserRoleEnum


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Returns absolute path to the repository root."""
    return REPO_ROOT


@pytest.fixture(scope="session")
def infra_dir(repo_root: Path) -> Path:
    """Returns absolute path to the infra directory."""
    return repo_root / "infra"


@pytest.fixture(scope="session")
def frontend_dir(repo_root: Path) -> Path:
    """Returns absolute path to the frontend directory."""
    return repo_root / "frontend"


@pytest.fixture
def e2e_user() -> UserModel:
    """Enterprise user fixture for The Iconic."""
    return UserModel(
        id=101,
        email="designer@theiconic.com.au",
        name="Enterprise Designer",
        roles=[UserRoleEnum.USER],
        picture="https://theiconic.com.au/profiles/designer.png",
    )


@pytest.fixture
def e2e_admin() -> UserModel:
    """Enterprise administrator fixture for The Iconic."""
    return UserModel(
        id=102,
        email="admin@theiconic.com.au",
        name="Enterprise Admin",
        roles=[UserRoleEnum.ADMIN],
        picture="https://theiconic.com.au/profiles/admin.png",
    )


@pytest.fixture
def e2e_creator() -> UserModel:
    """Enterprise creator fixture for The Iconic."""
    return UserModel(
        id=103,
        email="creator@theiconic.com.au",
        name="Enterprise Creator",
        roles=[UserRoleEnum.CREATOR],
        picture="https://theiconic.com.au/profiles/creator.png",
    )


@pytest.fixture
def e2e_external_user() -> UserModel:
    """External unauthorized user fixture."""
    return UserModel(
        id=999,
        email="attacker@external-unauthorized.com",
        name="External Attacker",
        roles=[UserRoleEnum.USER],
        picture="https://attacker.com/avatar.png",
    )


@pytest.fixture
def unauth_client(db_session_mock):
    """TestClient without authentication overrides, exercising genuine auth dependencies."""
    app.dependency_overrides.pop(get_current_user, None)

    async def override_get_db():
        yield db_session_mock

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as client:
        yield client

    app.dependency_overrides.clear()


@pytest.fixture
def auth_user_client(e2e_user, db_session_mock):
    """TestClient authenticated as standard enterprise user."""

    def override_get_current_user():
        return e2e_user

    async def override_get_db():
        yield db_session_mock

    app.dependency_overrides[get_current_user] = override_get_current_user
    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as client:
        yield client

    app.dependency_overrides.clear()


@pytest.fixture
def auth_admin_client(e2e_admin, db_session_mock):
    """TestClient authenticated as enterprise administrator."""

    def override_get_current_user():
        return e2e_admin

    async def override_get_db():
        yield db_session_mock

    app.dependency_overrides[get_current_user] = override_get_current_user
    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as client:
        yield client

    app.dependency_overrides.clear()


@pytest.fixture
def auth_creator_client(e2e_creator, db_session_mock):
    """TestClient authenticated as enterprise creator."""

    def override_get_current_user():
        return e2e_creator

    async def override_get_db():
        yield db_session_mock

    app.dependency_overrides[get_current_user] = override_get_current_user
    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as client:
        yield client

    app.dependency_overrides.clear()
