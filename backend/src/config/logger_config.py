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

import logging
import re
import sys
from os import getenv

from google.cloud.logging import Client as LoggerClient
from google.cloud.logging.handlers import CloudLoggingHandler


class SensitiveDataFilter(logging.Filter):
    """Filter that intercepts log records across all handlers and scrubs sensitive data."""

    PATTERNS: list[tuple[re.Pattern, str]] = [
        # 1. Bearer tokens (standalone or in text)
        (
            re.compile(r"(?i)\bBearer\s+(?!\[REDACTED\])[A-Za-z0-9\-._~+/]+=*"),
            "Bearer [REDACTED]",
        ),
        # 2. Authorization headers or dictionary mappings
        (
            re.compile(
                r"(?i)([\x27\"]?authorization[\x27\"]?\s*[:=]\s*[\x27\"]?)(?!(?:Bearer\s+)?\[REDACTED\])(?:Bearer\s+)?[^\x27\",\s]+([\x27\"]?)"
            ),
            r"\1[REDACTED]\2",
        ),
        # 3. Google Cloud API keys (starts with AIza and 30-45 chars)
        (
            re.compile(r"\bAIza[0-9A-Za-z\-_]{30,45}\b"),
            "[REDACTED_API_KEY]",
        ),
        # 4. Generic API keys, secrets, tokens in query params or key-value structures
        (
            re.compile(
                r"(?i)([\x27\"]?(?:api[_-]?key|apikey|client[_-]?secret|access[_-]?token)[\x27\"]?\s*[:=]\s*[\x27\"]?)(?!\[REDACTED\])[^\x27\",\s&]+([\x27\"]?)"
            ),
            r"\1[REDACTED]\2",
        ),
        # 5. Private Key PEM blocks
        (
            re.compile(
                r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"
            ),
            "[REDACTED_PRIVATE_KEY]",
        ),
    ]

    def scrub(self, text: str) -> str:
        """Applies regex redaction patterns sequentially to the input text."""
        if not isinstance(text, str):
            text = str(text)
        for pattern, replacement in self.PATTERNS:
            text = pattern.sub(replacement, text)
        return text

    def filter(self, record: logging.LogRecord) -> bool:
        """Intercepts the LogRecord and scrubs message content and arguments."""
        try:
            if record.args:
                record.msg = self.scrub(record.getMessage())
                record.args = ()
            elif isinstance(record.msg, str):
                record.msg = self.scrub(record.msg)
        except Exception:
            if isinstance(record.msg, str):
                record.msg = self.scrub(record.msg)
        return True


def setup_logging():
    """Configures the root logger and all handlers with sensitive data redaction.

    This should be called once at application startup.
    """
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)  # Set the minimum level for all handlers

    sensitive_filter = SensitiveDataFilter()

    # Clear any existing handlers to prevent duplicate logs
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)

    # Attach filter to root logger
    root_logger.addFilter(sensitive_filter)

    if getenv("ENVIRONMENT") == "production":
        # In PRODUCTION, attach the Google Cloud Logging handler.
        # This sends logs as structured JSON to Google Cloud.
        client = LoggerClient()
        handler = CloudLoggingHandler(client, name="creative-studio-main")
        handler.addFilter(sensitive_filter)
        root_logger.addHandler(handler)
    else:
        # In DEVELOPMENT, use a simple stream handler for readable console output.
        handler = logging.StreamHandler(sys.stderr)
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        )
        handler.setFormatter(formatter)
        handler.addFilter(sensitive_filter)
        root_logger.addHandler(handler)

    # Attach filter to Uvicorn and FastAPI loggers for full pipeline sanitization
    for logger_name in ("uvicorn", "uvicorn.access", "uvicorn.error", "fastapi"):
        app_logger = logging.getLogger(logger_name)
        app_logger.addFilter(sensitive_filter)
        for h in app_logger.handlers:
            h.addFilter(sensitive_filter)
