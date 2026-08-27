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

from typing import Annotated

from fastapi import APIRouter, Depends, Header

from src.auth.auth_guard import RoleChecker
from src.common.rate_limiter import rate_limit_ai, rate_limit_heavy
from src.users.user_model import UserRoleEnum
from src.workflows_executor.dto.workflows_executor_dto import (
    EditImageRequest,
    GenerateAudioRequest,
    GenerateImageRequest,
    GenerateTextRequest,
    GenerateVideoRequest,
    VirtualTryOnRequest,
)
from src.workflows_executor.workflows_executor_service import (
    WorkflowsExecutorService,
)

router = APIRouter(
    prefix="/api/workflows-executor",
    tags=["Workflows Executor"],
    responses={404: {"description": "Not found"}},
    dependencies=[
        Depends(
            RoleChecker(
                allowed_roles=[
                    UserRoleEnum.USER,
                    UserRoleEnum.WORKFLOWS,
                    UserRoleEnum.ADMIN,
                ]
            )
        )
    ],
)


@router.post("/generate_text", dependencies=[Depends(rate_limit_ai)])
async def generate_text(
    request: GenerateTextRequest,
    authorization: Annotated[str | None, Header()] = None,
    service: WorkflowsExecutorService = Depends(),
):
    return await service.generate_text(request, authorization)


@router.post("/generate_image", dependencies=[Depends(rate_limit_ai)])
async def generate_image(
    request: GenerateImageRequest,
    authorization: Annotated[str | None, Header()] = None,
    service: WorkflowsExecutorService = Depends(),
):
    return await service.generate_image(request, authorization)


@router.post("/edit_image", dependencies=[Depends(rate_limit_ai)])
async def edit_image(
    request: EditImageRequest,
    authorization: Annotated[str | None, Header()] = None,
    service: WorkflowsExecutorService = Depends(),
):
    return await service.edit_image(request, authorization)


@router.post("/generate_video", dependencies=[Depends(rate_limit_heavy)])
async def generate_video(
    request: GenerateVideoRequest,
    authorization: Annotated[str | None, Header()] = None,
    service: WorkflowsExecutorService = Depends(),
):
    return await service.generate_video(request, authorization)


@router.post("/virtual_try_on", dependencies=[Depends(rate_limit_ai)])
async def virtual_try_on(
    request: VirtualTryOnRequest,
    authorization: Annotated[str | None, Header()] = None,
    service: WorkflowsExecutorService = Depends(),
):
    return await service.virtual_try_on(request, authorization)


@router.post("/generate_audio", dependencies=[Depends(rate_limit_ai)])
async def generate_audio(
    request: GenerateAudioRequest,
    authorization: Annotated[str | None, Header()] = None,
    service: WorkflowsExecutorService = Depends(),
):
    return await service.generate_audio(request, authorization)
