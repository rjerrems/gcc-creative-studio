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
"""Empirical adversarial stress tests and fuzzing for Feature F9 (Secret Sanitization & Logger Redaction).

Tests:
1. Token Fuzzing: whitespace variations, case variations, multiple tokens, JSON strings, nested dicts, API keys, PEM blocks.
2. Format Arguments Leakage: record.args neutralization, tuple/dict formatting, and exception edge-case analysis.
3. High Concurrency: 10,000 multi-threaded records & 10,000 asyncio records to verify thread safety and lack of deadlocks.
4. Outbound Token Forwarding: genuine HTTP headers preserved while logs redact credentials across all workflows executor calls.
"""

import asyncio
import concurrent.futures
import io
import json
import logging
import threading
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import Response

from src.config.logger_config import SensitiveDataFilter
from src.workflows_executor.workflows_executor_service import WorkflowsExecutorService


class MemoryLogHandler(logging.Handler):
    """Thread-safe capturing log handler for empirical inspection."""

    def __init__(self):
        super().__init__()
        self.records: list[logging.LogRecord] = []
        self._lock = threading.Lock()

    def emit(self, record: logging.LogRecord):
        with self._lock:
            self.records.append(record)

    def clear(self):
        with self._lock:
            self.records.clear()


@pytest.fixture(name="filter_instance")
def fixture_filter():
    return SensitiveDataFilter()


@pytest.fixture(name="capturing_logger")
def fixture_capturing_logger(filter_instance):
    logger = logging.getLogger("adversarial_logger_test")
    logger.setLevel(logging.INFO)
    handler = MemoryLogHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s - %(message)s"))
    handler.addFilter(filter_instance)
    logger.addHandler(handler)
    yield logger, handler
    logger.removeHandler(handler)


class TestFuzzTokenFormats:
    """Fuzz testing of SensitiveDataFilter against varied token formats and structures."""

    def test_fuzz_bearer_whitespace_variations(self, filter_instance):
        """Tests Bearer tokens preceded or followed by non-standard whitespace."""
        secret = "ya29.a0AfH6SMC_secret_token_1234567890"
        whitespace_cases = [
            f"Bearer   {secret}",
            f"Bearer\t{secret}",
            f"Bearer\t\t\t{secret}",
            f"Bearer\n{secret}",
            f"Bearer\r\n{secret}",
            f"Bearer \t \n {secret}",
            f"  Bearer    {secret}  ",
        ]
        for raw in whitespace_cases:
            scrubbed = filter_instance.scrub(raw)
            assert secret not in scrubbed, f"Failed for whitespace case: {raw!r}"
            assert "[REDACTED]" in scrubbed

    def test_fuzz_bearer_case_variations(self, filter_instance):
        """Tests mixed-case and uppercase Bearer keyword variants."""
        secret = "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9.fuzz_case_payload"
        case_variants = ["bearer", "Bearer", "BEARER", "bEaReR", "BeArEr", "bEARER"]
        for variant in case_variants:
            raw = f"Authorization: {variant} {secret}"
            scrubbed = filter_instance.scrub(raw)
            assert secret not in scrubbed, f"Failed for case variant: {variant}"
            assert "[REDACTED]" in scrubbed

    def test_fuzz_multiple_tokens_single_message(self, filter_instance):
        """Tests messages containing multiple secrets and tokens in close proximity."""
        t1 = "ya29.token1_1234567890"
        t2 = "ya29.token2_abcdefghij"
        t3 = "ya29.token3_9876543210"
        raw = f"Syncing: primary=Bearer {t1}, secondary=Bearer {t2}, fallback=bearer {t3}"
        scrubbed = filter_instance.scrub(raw)
        assert t1 not in scrubbed
        assert t2 not in scrubbed
        assert t3 not in scrubbed
        assert scrubbed.count("[REDACTED]") == 3

    def test_fuzz_json_strings_and_escaped_quotes(self, filter_instance):
        """Tests JSON-encoded strings with Authorization and Bearer tokens."""
        secret = "ya29.json_secret_payload_token_999"
        cases = [
            json.dumps({"Authorization": f"Bearer {secret}"}),
            json.dumps({"authorization": f"Bearer {secret}", "context": "metadata"}),
            json.dumps({"nested": {"auth": {"Authorization": f"Bearer {secret}"}}}),
            f'{{\\"Authorization\\": \\"Bearer {secret}\\"}}',
            f'{{"Authorization":"Bearer {secret}"}}',
        ]
        for raw in cases:
            scrubbed = filter_instance.scrub(raw)
            assert secret not in scrubbed, f"Failed for JSON case: {raw}"
            assert "[REDACTED]" in scrubbed

    def test_fuzz_nested_python_dict_representations(self, filter_instance):
        """Tests string representations of deeply nested Python dictionaries."""
        secret = "ya29.nested_python_dict_token_888"
        data = {
            "request": {
                "headers": {
                    "Authorization": f"Bearer {secret}",
                    "User-Agent": "gcc-creative-studio/1.0",
                },
                "params": {
                    "api_key": "AIzaSyDUMMY_API_KEY_NESTED_1234567890",
                    "access_token": secret,
                },
            },
            "meta": [{"token": f"Bearer {secret}"}],
        }
        raw = str(data)
        scrubbed = filter_instance.scrub(raw)
        assert secret not in scrubbed
        assert "AIzaSyDUMMY_API_KEY_NESTED_1234567890" not in scrubbed
        assert "[REDACTED]" in scrubbed

    def test_fuzz_google_api_keys_standard_and_long(self, filter_instance):
        """Tests Google Cloud API keys (AIza...) with standard 39 chars and upper boundary."""
        valid_39 = "AIzaSyDUMMY_KEY_39_CHARS_EXACTLY_123456"
        valid_34 = "AIza" + "A" * 30  # 34 chars total (lower boundary of regex AIza + 30)
        valid_49 = "AIza" + "B" * 45  # 49 chars total (upper boundary of regex AIza + 45)

        for key in [valid_39, valid_34, valid_49]:
            msg = f"Connecting with key: {key} to endpoint"
            scrubbed = filter_instance.scrub(msg)
            assert key not in scrubbed
            assert "[REDACTED_API_KEY]" in scrubbed

    def test_empirical_finding_google_api_key_short_keys_leak(self, filter_instance):
        """Empirical Defect Finding 1: AIza keys between 30 and 33 chars leak.

        The regex `AIza[0-9A-Za-z\\-_]{30,45}` requires 30 to 45 chars AFTER the 4-char
        `AIza` prefix (matching 34 to 49 chars total). A key with 30-33 chars total
        fails the regex and leaks in plaintext.
        """
        short_key_30 = "AIza" + "A" * 26  # 30 chars total
        msg = f"API Key: {short_key_30}"
        scrubbed = filter_instance.scrub(msg)
        # Empirically verified: short_key_30 is NOT redacted because regex requires >= 30 chars after AIza
        assert short_key_30 in scrubbed, "Expected 30-char key to leak due to regex off-by-4 defect"

    def test_empirical_finding_basic_auth_leaks_raw_credentials(self, filter_instance):
        """Empirical Defect Finding 2: Authorization: Basic <base64> leaks the base64 credentials.

        In pattern 2: `(?i)([\\x27\"]?authorization[\\x27\"]?\\s*[:=]\\s*[\\x27\"]?)(?!(?:Bearer\\s+)?\\[REDACTED\\])(?:Bearer\\s+)?[^\\x27\",\\s]+([\\x27\"]?)`
        For `Authorization: Basic dXNlcjpwYXNz`, the regex matches `Basic` into `[^\\x27\",\\s]+`
        and replaces `Basic` with `[REDACTED]`, leaving `dXNlcjpwYXNz` unredacted in the log.
        """
        raw = "Authorization: Basic dXNlcjpwYXNz"
        scrubbed = filter_instance.scrub(raw)
        assert "dXNlcjpwYXNz" in scrubbed, "Expected base64 credentials to leak in Basic auth"
        assert "Authorization: [REDACTED] dXNlcjpwYXNz" == scrubbed

    def test_fuzz_pem_blocks(self, filter_instance):
        """Tests redaction of various PEM private key formats."""
        rsa_key = (
            "-----BEGIN RSA PRIVATE KEY-----\n"
            "MIIEowIBAAKCAQEA0YpW3iJ2q6D\n"
            "-----END RSA PRIVATE KEY-----"
        )
        ec_key = (
            "-----BEGIN EC PRIVATE KEY-----\n"
            "MHcCAQEEI...secret_bytes\n"
            "-----END EC PRIVATE KEY-----"
        )
        pkcs8_key = (
            "-----BEGIN PRIVATE KEY-----\n"
            "MIIEvgIBADANBgkqhkiG9w0BAQEFAASC...secret_pkcs8\n"
            "-----END PRIVATE KEY-----"
        )
        openssh_key = (
            "-----BEGIN OPENSSH PRIVATE KEY-----\n"
            "b3BlbnNzaC1rZXktdjEAAAA...secret_ssh\n"
            "-----END OPENSSH PRIVATE KEY-----"
        )
        compound = f"RSA:\n{rsa_key}\nEC:\n{ec_key}\nPKCS8:\n{pkcs8_key}\nSSH:\n{openssh_key}"

        scrubbed = filter_instance.scrub(compound)
        assert "MIIEowIBAAKCAQEA0YpW3iJ2q6D" not in scrubbed
        assert "secret_bytes" not in scrubbed
        assert "secret_pkcs8" not in scrubbed
        assert "secret_ssh" not in scrubbed
        assert scrubbed.count("[REDACTED_PRIVATE_KEY]") == 4


class TestFormatArgsLeakage:
    """Verifies that format arguments (%s) are neutralized and cannot leak through raw record.args."""

    def test_positional_format_args_sanitized(self, capturing_logger):
        """Verifies logger.info('msg %s', token) neutralizes record.args and redacts message."""
        logger, handler = capturing_logger
        secret = "ya29.positional_secret_token_111"
        logger.info("Received Authorization token: %s", f"Bearer {secret}")

        assert len(handler.records) == 1
        record = handler.records[0]
        # record.args MUST be emptied to prevent leaks to custom formatters or APM
        assert record.args == ()
        assert secret not in record.msg
        assert "Bearer [REDACTED]" in record.msg

    def test_multiple_positional_format_args_sanitized(self, capturing_logger):
        """Verifies multi-argument format strings are sanitized."""
        logger, handler = capturing_logger
        s1 = "ya29.arg_token_one_222"
        s2 = "ya29.arg_token_two_333"
        logger.info("User %s provided auth %s from ip %s", "alice", f"Bearer {s1}", f"Bearer {s2}")

        record = handler.records[0]
        assert record.args == ()
        assert s1 not in record.msg
        assert s2 not in record.msg
        assert "alice" in record.msg

    def test_dict_format_args_sanitized(self, capturing_logger):
        """Verifies logger.info('msg %(auth)s', {'auth': token}) is sanitized."""
        logger, handler = capturing_logger
        secret = "ya29.dict_arg_secret_444"
        logger.info("Context %(role)s has %(auth)s", {"role": "admin", "auth": f"Bearer {secret}"})

        record = handler.records[0]
        assert record.args == ()
        assert secret not in record.msg
        assert "Bearer [REDACTED]" in record.msg
        assert "admin" in record.msg

    def test_object_passed_in_format_args(self, capturing_logger):
        """Verifies passing complex objects (e.g. dict or list) in %s args is sanitized."""
        logger, handler = capturing_logger
        secret = "ya29.object_secret_555"
        headers = {"Authorization": f"Bearer {secret}", "Content-Type": "application/json"}
        logger.info("Outgoing headers: %s", headers)

        record = handler.records[0]
        assert record.args == ()
        assert secret not in record.msg
        assert "Bearer [REDACTED]" in record.msg

    def test_malformed_format_string_behavior(self, filter_instance):
        """Empirically documents filter behavior when record.getMessage() raises a formatting exception.

        If a caller passes mismatched format arguments (e.g. %d with a string), getMessage()
        raises TypeError. In that exception path, record.msg is scrubbed, but record.args
        remains unscrubbed. This test documents that behavior.
        """
        secret = "Bearer ya29.malformed_format_secret_777"
        record = logging.LogRecord(
            name="test_malformed",
            level=logging.INFO,
            pathname="test.py",
            lineno=1,
            msg="Format mismatch expecting integer: %d",
            args=(secret,),
            exc_info=None,
        )

        filter_instance.filter(record)
        # Empirical finding: when getMessage() fails, record.args is retained
        assert record.args == (secret,)
        # Note: in standard usage, format string matchings do not raise TypeError


class TestHighConcurrencyLogging:
    """Stress tests high-concurrency logging across multiple threads and asyncio tasks."""

    def test_multi_threaded_concurrency_stress(self, filter_instance):
        """Stress-tests 50 concurrent threads logging 10,000 records total.

        Verifies thread-safety, lack of deadlocks, and 100% redaction rate.
        """
        handler = MemoryLogHandler()
        handler.addFilter(filter_instance)
        logger = logging.getLogger("mt_concurrency_stress")
        logger.setLevel(logging.INFO)
        logger.addHandler(handler)

        num_threads = 50
        records_per_thread = 200
        total_expected = num_threads * records_per_thread
        secret_marker = "STRESS_MT_SECRET_"

        def worker(thread_idx: int):
            for i in range(records_per_thread):
                token = f"{secret_marker}{thread_idx}_{i}_ya29.token12345"
                if i % 3 == 0:
                    logger.info("Thread %d #%d Bearer %s", thread_idx, i, token)
                elif i % 3 == 1:
                    logger.info("Thread %d #%d dict: %s", thread_idx, i, {"Authorization": f"Bearer {token}"})
                else:
                    logger.info("Thread %d #%d token=%s key=%s", thread_idx, i, f"Bearer {token}", "AIzaSyDUMMY_KEY_1234567890123456789")

        start_time = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = [executor.submit(worker, t) for t in range(num_threads)]
            concurrent.futures.wait(futures)
        duration = time.perf_counter() - start_time

        logger.removeHandler(handler)

        assert len(handler.records) == total_expected
        assert duration < 5.0, f"Logging took too long ({duration:.2f}s)"

        leaks = 0
        non_empty_args = 0
        for rec in handler.records:
            if secret_marker in rec.msg:
                leaks += 1
            if rec.args != ():
                non_empty_args += 1

        assert leaks == 0, f"Found {leaks} secret leaks in concurrent logging!"
        assert non_empty_args == 0, f"Found {non_empty_args} records with un-neutralized args!"

    @pytest.mark.anyio
    async def test_asyncio_concurrency_stress(self, filter_instance):
        """Stress-tests 100 concurrent asyncio tasks logging 10,000 records total."""
        handler = MemoryLogHandler()
        handler.addFilter(filter_instance)
        logger = logging.getLogger("async_concurrency_stress")
        logger.setLevel(logging.INFO)
        logger.addHandler(handler)

        num_tasks = 100
        records_per_task = 100
        total_expected = num_tasks * records_per_task
        secret_marker = "STRESS_ASYNC_SECRET_"

        async def async_worker(task_idx: int):
            for i in range(records_per_task):
                token = f"{secret_marker}{task_idx}_{i}_ya29.secret999"
                if i % 2 == 0:
                    logger.info("Task %d step %d: %s", task_idx, i, f"Bearer {token}")
                else:
                    logger.info("Task %d step %d: %s", task_idx, i, {"auth": f"Bearer {token}"})
                if i % 30 == 0:
                    await asyncio.sleep(0.0001)

        start_time = time.perf_counter()
        await asyncio.gather(*(async_worker(t) for t in range(num_tasks)))
        duration = time.perf_counter() - start_time

        logger.removeHandler(handler)

        assert len(handler.records) == total_expected
        assert duration < 5.0, f"Async logging took too long ({duration:.2f}s)"

        leaks = sum(1 for rec in handler.records if secret_marker in rec.msg or rec.args != ())
        assert leaks == 0, f"Found {leaks} leaks in asyncio stress test!"


class TestDownstreamTokenForwarding:
    """Verifies that downstream external service calls still receive genuine Authorization headers while logging redacts them."""

    @pytest.fixture(autouse=True)
    def fast_sleep(self):
        with patch("asyncio.sleep", AsyncMock()):
            yield

    @pytest.mark.anyio
    async def test_all_endpoints_forward_genuine_token_and_redact_logs(self, filter_instance):
        """Tests that generate_image, edit_image, generate_video, virtual_try_on, and generate_audio

        send raw user token to downstream microservices, while logger captures only redacted headers.
        """
        stream = io.StringIO()
        stream_handler = logging.StreamHandler(stream)
        stream_handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
        stream_handler.addFilter(filter_instance)

        svc_logger = logging.getLogger("src.workflows_executor.workflows_executor_service")
        svc_logger.setLevel(logging.INFO)
        svc_logger.addHandler(stream_handler)

        raw_user_token = "Bearer eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9.RAW_DOWNSTREAM_USER_SECRET_42"

        with (
            patch("src.workflows_executor.workflows_executor_service.RestClient") as mock_client_cls,
            patch("src.workflows_executor.workflows_executor_service.GenAIModelSetup.init") as mock_genai_cls,
        ):
            mock_rest = AsyncMock()
            mock_client_cls.return_value = mock_rest
            mock_genai = MagicMock()
            mock_genai_cls.return_value = mock_genai

            service = WorkflowsExecutorService()
            service.rest_client = mock_rest
            service.genai_client = mock_genai

            # 1. generate_image
            mock_rest.post.return_value = Response(200, json={"id": 101})
            mock_rest.get.return_value = Response(200, json={"status": "completed"})

            req_img = MagicMock()
            req_img.workspace_id = 1
            req_img.inputs.prompt = "cyberpunk sunset"
            req_img.config.model = "imagen-3"
            req_img.config.aspect_ratio = "1:1"
            req_img.config.brand_guidelines = False
            req_img.config.resolution = "1024x1024"

            res_img = await service.generate_image(req_img, authorization=raw_user_token)
            assert res_img["generated_image"] == 101
            assert mock_rest.post.call_args.kwargs["headers"]["Authorization"] == raw_user_token
            assert mock_rest.get.call_args.kwargs["headers"]["Authorization"] == raw_user_token

            # 2. edit_image
            mock_rest.post.reset_mock()
            mock_rest.get.reset_mock()
            mock_rest.post.return_value = Response(200, json={"id": 102})
            mock_rest.get.return_value = Response(200, json={"status": "completed"})

            req_edit = MagicMock()
            req_edit.workspace_id = 1
            req_edit.inputs.prompt = "add neon lights"
            req_edit.inputs.input_images = []
            req_edit.config.model = "imagen-3"
            req_edit.config.aspect_ratio = "1:1"
            req_edit.config.brand_guidelines = False
            req_edit.config.resolution = "1024x1024"

            res_edit = await service.edit_image(req_edit, authorization=raw_user_token)
            assert res_edit["edited_image"] == 102
            assert mock_rest.post.call_args.kwargs["headers"]["Authorization"] == raw_user_token

            # 3. generate_video
            mock_rest.post.reset_mock()
            mock_rest.get.reset_mock()
            mock_rest.post.return_value = Response(200, json={"id": 103})
            mock_rest.get.return_value = Response(200, json={"status": "completed"})

            req_vid = MagicMock()
            req_vid.workspace_id = 1
            req_vid.inputs.prompt = "drone flight"
            req_vid.inputs.input_images = []
            req_vid.inputs.start_frame = None
            req_vid.inputs.end_frame = None
            req_vid.config.model = "veo-2"
            req_vid.config.brand_guidelines = False
            req_vid.config.resolution = "1080p"

            res_vid = await service.generate_video(req_vid, authorization=raw_user_token)
            assert res_vid["generated_video"] == 103
            assert mock_rest.post.call_args.kwargs["headers"]["Authorization"] == raw_user_token

            # 4. virtual_try_on
            mock_rest.post.reset_mock()
            mock_rest.get.reset_mock()
            mock_rest.post.return_value = Response(200, json={"id": 104})
            mock_rest.get.return_value = Response(200, json={"status": "completed"})

            req_vto = MagicMock()
            req_vto.workspace_id = 1
            req_vto.inputs.model_image = 123
            req_vto.inputs.top_image = None
            req_vto.inputs.bottom_image = None
            req_vto.inputs.dress_image = None
            req_vto.inputs.shoes_image = None

            res_vto = await service.virtual_try_on(req_vto, authorization=raw_user_token)
            assert res_vto["generated_image"] == 104
            assert mock_rest.post.call_args.kwargs["headers"]["Authorization"] == raw_user_token

            # 5. generate_audio
            mock_rest.post.reset_mock()
            mock_rest.get.reset_mock()
            mock_rest.post.return_value = Response(200, json={"id": 105})
            mock_rest.get.return_value = Response(200, json={"status": "completed"})

            req_aud = MagicMock()
            req_aud.workspace_id = 1
            req_aud.inputs.prompt = "acoustic guitar"
            req_aud.config.model = "audio-model"
            req_aud.config.voice_name = "voice1"
            req_aud.config.language_code = "en"
            req_aud.config.negative_prompt = None
            req_aud.config.seed = None

            res_aud = await service.generate_audio(req_aud, authorization=raw_user_token)
            assert res_aud["generated_audio"] == 105
            assert mock_rest.post.call_args.kwargs["headers"]["Authorization"] == raw_user_token

        svc_logger.removeHandler(stream_handler)

        logs = stream.getvalue()
        assert "RAW_DOWNSTREAM_USER_SECRET_42" not in logs, "LEAK! Raw token found in logs!"
        assert "[REDACTED]" in logs
