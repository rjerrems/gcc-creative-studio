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
"""Pydantic schemas for workbench."""


from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic.alias_generators import to_camel


class Clip(BaseModel):
    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
    )

    asset_id: str
    url: str
    start_time: float = Field(
        default=0.0,
        ge=0.0,
        description="Start time on timeline in seconds (>= 0.0)",
    )
    duration: float = Field(
        ...,
        gt=0.0,
        le=300.0,
        description="Clip duration in seconds (0.0 < duration <= 300.0)",
    )
    offset: float = Field(
        default=0.0,
        ge=0.0,
        description="Asset trim offset in seconds (>= 0.0)",
    )
    track_index: int = Field(
        default=0,
        ge=0,
        description="Track layer index (>= 0)",
    )
    type: Literal["video", "audio"]


class TimelineRequest(BaseModel):
    clips: list[Clip] = Field(
        ...,
        min_length=1,
        max_length=50,
        description="List of clips in timeline (1 to 50 clips)",
    )
    output_format: str = "mp4"
    width: int | None = Field(
        default=1920,
        ge=128,
        le=3840,
        description="Output video width in pixels (128 to 3840)",
    )
    height: int | None = Field(
        default=1080,
        ge=128,
        le=2160,
        description="Output video height in pixels (128 to 2160)",
    )

    @model_validator(mode="after")
    def validate_total_timeline_duration(self) -> "TimelineRequest":
        if self.clips:
            total_duration = max(c.start_time + c.duration for c in self.clips)
            if total_duration > 600.0:
                raise ValueError(
                    f"Total timeline duration ({total_duration:.2f}s) cannot exceed 600.0 seconds (10 minutes)."
                )
        return self
