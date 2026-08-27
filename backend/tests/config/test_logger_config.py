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
"""Unit tests for SensitiveDataFilter and Logger Configuration (Feature F9)."""

import io
import logging
from unittest.mock import patch

import pytest

from src.config.logger_config import SensitiveDataFilter, setup_logging


@pytest.fixture(name="filter_instance")
def fixture_filter_instance():
    return SensitiveDataFilter()


def test_scrub_bearer_token(filter_instance):
    """Verifies that standard Bearer tokens in log strings are scrubbed."""
    raw = "Header Authorization: Bearer mock-test-token-xyz123_abc456"
    scrubbed = filter_instance.scrub(raw)
    assert "Bearer [REDACTED]" in scrubbed
    assert "mock-test-token" not in scrubbed


def test_scrub_bearer_token_case_insensitive(filter_instance):
    """Verifies that lowercase bearer tokens are scrubbed."""
    raw = "incoming token: bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIi"
    scrubbed = filter_instance.scrub(raw)
    assert "[REDACTED]" in scrubbed
    assert "eyJhbGci" not in scrubbed


def test_scrub_authorization_dict_mapping(filter_instance):
    """Verifies that dictionary string representations of Authorization headers are scrubbed."""
    raw = "Headers: {'Authorization': 'Bearer secret-12345', 'Content-Type': 'application/json'}"
    scrubbed = filter_instance.scrub(raw)
    assert "'Authorization': '[REDACTED]'" in scrubbed or "'Authorization': 'Bearer [REDACTED]'" in scrubbed
    assert "secret-12345" not in scrubbed
    assert "application/json" in scrubbed


def test_scrub_authorization_colon_header(filter_instance):
    """Verifies that HTTP header style Authorization: Bearer <token> is scrubbed."""
    raw = "Authorization: Bearer my-top-secret-token"
    scrubbed = filter_instance.scrub(raw)
    assert "Authorization: [REDACTED]" in scrubbed or "Bearer [REDACTED]" in scrubbed
    assert "my-top-secret-token" not in scrubbed


def test_scrub_google_api_key(filter_instance):
    """Verifies that 39-character Google Cloud API keys starting with AIza are scrubbed."""
    raw = "Connecting with Google API Key: AIzaSyDUMMY_GOOGLE_API_KEY_VAL12345678"
    scrubbed = filter_instance.scrub(raw)
    assert "[REDACTED_API_KEY]" in scrubbed
    assert "AIzaSyDUMMY" not in scrubbed


def test_scrub_generic_api_keys_and_secrets(filter_instance):
    """Verifies that api_key, client_secret, and access_token key-value patterns are scrubbed."""
    raw = "Connecting to service with api_key=secretKey123&client_secret=pass456&access_token=tok789"
    scrubbed = filter_instance.scrub(raw)
    assert "secretKey123" not in scrubbed
    assert "pass456" not in scrubbed
    assert "tok789" not in scrubbed


def test_scrub_private_key_pem_block(filter_instance):
    """Verifies that full PEM private key blocks are scrubbed."""
    raw = (
        "Server RSA key:\n"
        "-----BEGIN RSA PRIVATE KEY-----\n"
        "MIIEowIBAAKCAQEA0YpW3i...\n"
        "-----END RSA PRIVATE KEY-----\n"
        "Key loaded."
    )
    scrubbed = filter_instance.scrub(raw)
    assert "[REDACTED_PRIVATE_KEY]" in scrubbed
    assert "MIIEowIBAAKCAQEA0YpW3i" not in scrubbed


def test_scrub_compound_line_with_multiple_secrets(filter_instance):
    """Verifies that multiple secrets in a single log line are all scrubbed."""
    raw = "auth=Bearer secretA, key=AIzaSySecretGoogleApiKey123456789012"
    scrubbed = filter_instance.scrub(raw)
    assert "secretA" not in scrubbed
    assert "AIzaSySecret" not in scrubbed


def test_benign_log_message_preserved(filter_instance):
    """Verifies that benign log messages without sensitive data are unaltered."""
    msg = "Rendered timeline for project 42 with 5 clips successfully."
    assert filter_instance.scrub(msg) == msg


def test_filter_idempotent(filter_instance):
    """Verifies that running scrub on already redacted text does not duplicate tags."""
    already_redacted = "Authorization: Bearer [REDACTED], Key: [REDACTED_API_KEY]"
    assert filter_instance.scrub(already_redacted) == already_redacted


def test_filter_log_record_with_message_args(filter_instance):
    """Verifies that filter() scrubs records where msg has %s formatting arguments."""
    record = logging.LogRecord(
        name="test_logger",
        level=logging.INFO,
        pathname="service.py",
        lineno=42,
        msg="User Authorization token is: %s",
        args=("Bearer confidential-token-999",),
        exc_info=None,
    )
    res = filter_instance.filter(record)
    assert res is True
    assert "confidential-token-999" not in record.msg
    assert "Bearer [REDACTED]" in record.msg
    assert record.args == ()


def test_setup_logging_attaches_sensitive_filter():
    """Verifies that setup_logging attaches SensitiveDataFilter to root logger and handlers."""
    with patch("src.config.logger_config.getenv", return_value="development"):
        setup_logging()
        root = logging.getLogger()

        # Check root logger has SensitiveDataFilter
        assert any(isinstance(f, SensitiveDataFilter) for f in root.filters)

        # Check all attached handlers have SensitiveDataFilter
        assert len(root.handlers) > 0
        for handler in root.handlers:
            assert any(isinstance(f, SensitiveDataFilter) for f in handler.filters)


def test_end_to_end_logging_stream_redaction():
    """Verifies that logging an actual message through logger writes redacted content to stream."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    sensitive_filter = SensitiveDataFilter()
    handler.addFilter(sensitive_filter)

    test_logger = logging.getLogger("e2e_secret_test")
    test_logger.setLevel(logging.INFO)
    test_logger.addHandler(handler)

    test_logger.info("Call backend with Authorization: %s", "Bearer token-value-12345")

    output = stream.getvalue()
    assert "token-value-12345" not in output
    assert "Bearer [REDACTED]" in output
