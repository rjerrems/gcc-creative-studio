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

import json
from typing import Any

import google.auth
from google.auth.exceptions import DefaultCredentialsError
from pydantic import Field, computed_field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def parse_cors_origins(raw: Any, frontend_url: str = "") -> list[str]:
    """Parses CORS origins from JSON array string, comma-delimited string, or list.

    Trims whitespace, filters empty elements, and falls back to frontend_url if empty.
    """
    origins: list[str] = []
    if isinstance(raw, list):
        origins = [str(item).strip() for item in raw if str(item).strip()]
    elif raw and str(raw).strip():
        trimmed = str(raw).strip()
        if trimmed.startswith("["):
            try:
                parsed = json.loads(trimmed)
                if isinstance(parsed, list):
                    origins = [
                        str(item).strip() for item in parsed if str(item).strip()
                    ]
                elif isinstance(parsed, str) and parsed.strip():
                    origins = [parsed.strip()]
            except Exception:
                inner = (
                    trimmed.lstrip("[").rstrip("]").replace('"', "").replace("'", "")
                )
                origins = [
                    item.strip() for item in inner.split(",") if item.strip()
                ]
        else:
            origins = [
                item.strip() for item in trimmed.split(",") if item.strip()
            ]

    if not origins and frontend_url and str(frontend_url).strip():
        origins = [str(frontend_url).strip()]

    return origins


class ConfigService(BaseSettings):
    """Manages application configuration using Pydantic.
    It automatically reads from environment variables, provides type safety,
    and fails fast if critical settings are missing.
    """

    # This tells Pydantic to look for a .env file for local development.
    # In production (e.g., Cloud Run), where this file doesn't exist,
    # Pydantic will automatically and correctly fall back to using
    # system environment variables.
    # The path is relative to this file's location (src/config/).
    model_config = SettingsConfigDict(
        case_sensitive=True,
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Core Project Settings ---
    PROJECT_ID: str = ""
    LOCATION: str = "global"
    ENVIRONMENT: str = "development"
    FRONTEND_URL: str = "http://localhost:4200"
    BACKEND_URL: str = "http://localhost:8080"
    CORS_ORIGINS: str | None = "http://localhost:4200, https://app.theiconic.com.au"
    LOG_LEVEL: str = "INFO"
    INIT_VERTEX: bool = True

    # --- Google Identity ---
    GOOGLE_TOKEN_AUDIENCE: str = ""
    ALLOWED_ORGS_STR: str = Field(
        default="", alias="IDENTITY_PLATFORM_ALLOWED_ORGS"
    )

    # --- Storage ---
    # The defaults will be set in the validator below to prevent recursion.
    GENMEDIA_BUCKET: str = ""

    # --- Gemini ---
    GEMINI_MODEL_ID: str = "gemini-2.5-pro"
    GEMINI_AUDIO_ANALYSIS_MODEL_ID: str = "gemini-2.5-pro"

    # --- Database Configuration ---
    INSTANCE_CONNECTION_NAME: str = ""
    DB_USER: str = "postgres"
    DB_PASS: str = "password"
    DB_NAME: str = "creative_studio"
    USE_CLOUD_SQL_AUTH_PROXY: bool = False
    DB_HOST: str = "localhost"
    DB_PORT: str = "5432"

    # --- Veo ---
    VEO_MODEL_ID: str = "veo-3.1-generate-001"

    # --- VTO ---
    VTO_MODEL_ID: str = "virtual-try-on-001"

    # --- Lyria ---
    LYRIA_MODEL_VERSION: str = "lyria-002"
    LYRIA_PROJECT_ID: str = ""

    # --- Imagen ---
    MODEL_IMAGEN_PRODUCT_RECONTEXT: str = (
        "imagen-product-recontext-preview-06-30"
    )
    IMAGEN_GENERATED_SUBFOLDER: str = "generated_images"
    IMAGEN_EDITED_SUBFOLDER: str = "edited_images"
    IMAGEN_RECONTEXT_SUBFOLDER: str = "recontext_images"

    # --- Email Service ---
    SENDER_EMAIL: str = (
        ""  # The email address to send from (e.g., no-reply@your-domain.com)
    )
    ADMIN_USER_EMAIL: str = "system"

    # --- Workflows ---
    WORKFLOWS_LOCATION: str = "us-central1"
    WORKFLOWS_EXECUTOR_URL: str = (
        "http://localhost:8080"  # This service could be deployed alone in the future
    )
    BACKEND_SERVICE_ACCOUNT_EMAIL: str = ""

    # --- Rate Limiting & Spend Guardrails (F10) ---
    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_DEFAULT_PER_MINUTE: int = 60
    RATE_LIMIT_AI_PER_MINUTE: int = 15
    RATE_LIMIT_HEAVY_PER_MINUTE: int = 5

    @model_validator(mode="before")
    @classmethod
    def get_default_project_id(cls, values: Any) -> Any:
        """Sets the default PROJECT_ID from ADC if not provided in the environment."""
        if not values.get("PROJECT_ID"):
            try:
                _, project_id = google.auth.default()
                if project_id:
                    values["PROJECT_ID"] = project_id
            except DefaultCredentialsError:
                pass  # Fail gracefully, let required fields catch this if needed.
        return values

    @field_validator("ENVIRONMENT", mode="before")
    @classmethod
    def default_environment_if_empty(cls, v: Any) -> Any:
        """Sets ENVIRONMENT to default 'development' if empty or whitespace."""
        if v is None or not str(v).strip():
            return "development"
        return str(v).strip()

    @field_validator("RATE_LIMIT_ENABLED", mode="before")
    @classmethod
    def validate_rate_limit_enabled(cls, v: Any) -> bool:
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.strip().lower() in ("true", "1", "yes", "on", "t")
        return bool(v) if v is not None else True

    @field_validator("RATE_LIMIT_DEFAULT_PER_MINUTE", mode="before")
    @classmethod
    def validate_rate_limit_default(cls, v: Any) -> int:
        try:
            val = int(v)
            return val if val > 0 else 60
        except (ValueError, TypeError):
            return 60

    @field_validator("RATE_LIMIT_AI_PER_MINUTE", mode="before")
    @classmethod
    def validate_rate_limit_ai(cls, v: Any) -> int:
        try:
            val = int(v)
            return val if val > 0 else 15
        except (ValueError, TypeError):
            return 15

    @field_validator("RATE_LIMIT_HEAVY_PER_MINUTE", mode="before")
    @classmethod
    def validate_rate_limit_heavy(cls, v: Any) -> int:
        try:
            val = int(v)
            return val if val > 0 else 5
        except (ValueError, TypeError):
            return 5

    # <<< FIX 2: New validator to handle dependent default values >>>
    @model_validator(mode="after")
    def set_dependent_defaults(self) -> "ConfigService":
        """Sets default values for fields that depend on other fields (like PROJECT_ID),
        after the initial values have been loaded and validated.
        """
        if not self.PROJECT_ID:
            raise ValueError(
                "PROJECT_ID could not be determined. Please set it via environment variable.",
            )

        # If these fields were not set by environment variables, set their default now.
        if not self.GENMEDIA_BUCKET:
            self.GENMEDIA_BUCKET = f"{self.PROJECT_ID}-assets"

        if self.ENVIRONMENT == "production":
            if not self.ALLOWED_ORGS:
                raise ValueError(
                    "ALLOWED_ORGS_STR (IDENTITY_PLATFORM_ALLOWED_ORGS) must not be empty when ENVIRONMENT is 'production'."
                )

            origins = self.CORS_ORIGINS_LIST
            if not origins:
                raise ValueError(
                    "CORS_ORIGINS or FRONTEND_URL must not be empty when ENVIRONMENT is 'production'."
                )
            if "*" in origins:
                raise ValueError(
                    "Wildcard CORS origin '*' is disallowed in production."
                )

        return self

    @computed_field
    @property
    def CORS_ORIGINS_LIST(self) -> list[str]:
        return parse_cors_origins(self.CORS_ORIGINS, self.FRONTEND_URL)

    # This computed field cleanly separates the raw string from the processed set.
    @computed_field
    @property
    def ALLOWED_ORGS(self) -> set[str]:
        return set(
            org.strip().lower()
            for org in self.ALLOWED_ORGS_STR.split(",")
            if org.strip()
        )

    @computed_field
    @property
    def VIDEO_BUCKET(self) -> str:
        return f"{self.GENMEDIA_BUCKET}/videos"

    @computed_field
    @property
    def IMAGE_BUCKET(self) -> str:
        return f"{self.GENMEDIA_BUCKET}/images"


# Create a single, cached instance of the settings to be used throughout the app.
config_service = ConfigService()
