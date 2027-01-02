"""Focused regression tests for the plain ``/ask`` Gemini generation path.

All provider calls are mocked.  These tests reproduce the production timeout
unit regression (HttpOptions.timeout is milliseconds, not seconds) and cover
the surrounding request/config/error/diagnostics behaviour.
"""

import base64
import contextlib
import io
import re
import sys
import os
import unittest
from unittest import mock

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import app as appmod
import model_registry as reg
import step5_generate as gen
from google.genai import types


class FakeResponse:
    def __init__(self, text):
        self.text = text


class FakeApiError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class _RateLimitReset(unittest.TestCase):
    def setUp(self):
        appmod._request_log.clear()
        appmod._operation_counters.clear()
        self.addCleanup(appmod._request_log.clear)
        self.addCleanup(appmod._operation_counters.clear)


def _latency_lines(output):
    return [line for line in output.splitlines() if line.startswith("[latency]")]


def _field(line, name):
    match = re.search(rf"\b{re.escape(name)}=([^\s]+)", line)
    return match.group(1) if match else None


def _thought_only_response(finish_reason=types.FinishReason.MAX_TOKENS):
    part = types.Part(text="internal reasoning", thought=True)
    cand = types.Candidate(
        content=types.Content(role="model", parts=[part]),
        finish_reason=finish_reason,
    )
    return types.GenerateContentResponse(candidates=[cand])


def _docs_plan():
    return {
        "intent": "answer",
        "topics": ["semiconductors"],
        "style": "standard",
        "routed": True,
        "retrieval_queries": None,
        "explicit_sources": [],
        "explicit_units": [],
        "missing_unit_sources": [],
        "unit_only_request": False,
        "question_spec": None,
        "format_notes": "",
    }


class TestPlainAskTimeoutRegression(_RateLimitReset):
    def test_request_survives_sdk_millisecond_timeout_enforcement(self):
        """Reproduce the original failure: 120 was read as 120 ms, not seconds.

        The fake SDK enforces HttpOptions.timeout in milliseconds, just like
        google-genai does.  A provider call that needs 1 second therefore
        reproduces the old 504 timeout until the endpoint passes a sensible
        timeout in milliseconds.
        """
        captured = {}

        def fake_generate(model, contents, config):
            timeout_ms = config.http_options.timeout
            captured["timeout_ms"] = timeout_ms
            captured["config"] = config
            if timeout_ms is None or timeout_ms < 1000:
                raise TimeoutError("request timed out")
            return FakeResponse("A Zener diode works in reverse breakdown.")

        with mock.patch.object(appmod.client.models, "generate_content", side_effect=fake_generate):
            with appmod.app.test_client() as client:
                resp = client.post(
                    "/ask",
                    json={
                        "prompt": "What is a Zener diode?",
                        "model": "gemini-4-hydrogen",
                        "thinking_level": "MEDIUM",
                    },
                )

        self.assertEqual(resp.status_code, 200, resp.get_data(as_text=True))
        self.assertEqual(resp.get_json()["response"], "A Zener diode works in reverse breakdown.")
        self.assertIsNotNone(captured["timeout_ms"])
        self.assertGreaterEqual(captured["timeout_ms"], 20000)
        self.assertGreaterEqual(captured["config"].http_options.timeout, 120000)

    def test_default_timeout_constant_is_seconds_converted_to_ms(self):
        self.assertEqual(appmod.REQUEST_TIMEOUT_MS, appmod.REQUEST_TIMEOUT * 1000)
        self.assertGreaterEqual(appmod.REQUEST_TIMEOUT_MS, 90000)

    def test_configured_timeout_constant_is_used_in_plain_config(self):
        captured = {}

        def fake_generate(model, contents, config):
            captured["config"] = config
            return FakeResponse("ok")

        with mock.patch.object(appmod, "REQUEST_TIMEOUT_MS", 95000), \
             mock.patch.object(appmod.client.models, "generate_content", side_effect=fake_generate):
            with appmod.app.test_client() as client:
                resp = client.post("/ask", json={"prompt": "hello"})

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(captured["config"].http_options.timeout, 95000)


class TestPlainAskRequestConfiguration(_RateLimitReset):
    def test_valid_plain_request_preserves_model_thinking_history_and_schema(self):
        captured = {}

        def fake_generate(model, contents, config):
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            return FakeResponse("visible answer")

        out = io.StringIO()
        with mock.patch.object(appmod.client.models, "generate_content", side_effect=fake_generate), \
             contextlib.redirect_stdout(out):
            with appmod.app.test_client() as client:
                resp = client.post(
                    "/ask",
                    json={
                        "prompt": "Explain the photoelectric effect",
                        "model": "gemini-4-hydrogen",
                        "thinking_level": "HIGH",
                        "history": [
                            {"role": "user", "text": "Earlier question"},
                            {"role": "assistant", "text": "Earlier answer"},
                        ],
                    },
                )

        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["response"], "visible answer")
        self.assertEqual(data["model"], "gemini-4-hydrogen")
        self.assertIsNotNone(data["request_id"])
        self.assertEqual(captured["model"], "gemini-4-hydrogen")
        self.assertEqual(captured["config"].thinking_config.thinking_level, "HIGH")
        self.assertIsNone(captured["config"].temperature)
        self.assertEqual(captured["config"].system_instruction, appmod.DISPLAY_INSTRUCTIONS)
        self.assertEqual(captured["config"].http_options.retry_options.attempts, 2)
        # History is sent first, then the current user turn.
        self.assertEqual([c.role for c in captured["contents"]], ["user", "model", "user"])
        self.assertEqual(captured["contents"][0].parts[0].text, "Earlier question")
        self.assertEqual(captured["contents"][1].parts[0].text, "Earlier answer")
        self.assertEqual(captured["contents"][-1].parts[0].text, "Explain the photoelectric effect")

    def test_gemini4_output_floor_is_applied(self):
        captured = {}

        def fake_generate(model, contents, config):
            captured["config"] = config
            return FakeResponse("ok")

        with mock.patch.object(appmod.client.models, "generate_content", side_effect=fake_generate):
            with appmod.app.test_client() as client:
                resp = client.post(
                    "/ask",
                    json={"prompt": "hi", "model": "gemini-4-hydrogen"},
                )

        self.assertEqual(resp.status_code, 200)
        self.assertGreaterEqual(
            captured["config"].max_output_tokens,
            gen.GEMINI4_MIN_OUTPUT_TOKENS,
        )

    def test_invalid_thinking_level_is_normalised_without_changing_model(self):
        captured = {}

        def fake_generate(model, contents, config):
            captured["model"] = model
            captured["config"] = config
            return FakeResponse("ok")

        with mock.patch.object(appmod.client.models, "generate_content", side_effect=fake_generate):
            with appmod.app.test_client() as client:
                resp = client.post(
                    "/ask",
                    json={
                        "prompt": "hi",
                        "model": "gemini-4-hydrogen",
                        "thinking_level": "MINIMAL",
                    },
                )

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(captured["model"], "gemini-4-hydrogen")
        # MINIMAL is not valid for Gemini 4; registry falls back to its default.
        self.assertEqual(captured["config"].thinking_config.thinking_level, "MEDIUM")

    def test_unsupported_model_is_rejected_without_sdk_call(self):
        with mock.patch.object(appmod.client.models, "generate_content") as generate:
            with appmod.app.test_client() as client:
                resp = client.post("/ask", json={"prompt": "hi", "model": "gemini-9"})
        self.assertEqual(resp.status_code, 400)
        self.assertNotIn("gemini-9", resp.get_json().get("response", ""))
        generate.assert_not_called()

    def test_multimodal_plain_request_keeps_attachment_and_selected_model(self):
        attachment = b"SECRET_ATTACHMENT_BYTES"
        attachment_b64 = base64.b64encode(attachment).decode("ascii")
        captured = {}

        def fake_generate(model, contents, config):
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            return FakeResponse("image answer")

        with mock.patch.object(appmod.client.models, "generate_content", side_effect=fake_generate):
            with appmod.app.test_client() as client:
                resp = client.post(
                    "/ask",
                    json={
                        "prompt": "Read this attachment",
                        "model": "gemini-4-hydrogen",
                        "thinking_level": "HIGH",
                        "files": [{"fileData": attachment_b64, "fileMime": "image/png"}],
                    },
                )

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(captured["model"], "gemini-4-hydrogen")
        self.assertEqual(captured["config"].thinking_config.thinking_level, "HIGH")
        parts = captured["contents"][-1].parts
        self.assertGreaterEqual(len(parts), 2)
        self.assertEqual(parts[0].text, "Read this attachment")
        self.assertEqual(parts[1].inline_data.mime_type, "image/png")
        self.assertEqual(parts[1].inline_data.data, attachment)


class TestPlainAskSafeErrorsAndDiagnostics(_RateLimitReset):
    def test_provider_timeout_returns_safe_504_and_logs_failure(self):
        secret = "SECRET_PROVIDER_DETAIL_SHOULD_NOT_LEAK"

        def failing_generate(model, contents, config):
            raise TimeoutError(f"deadline exceeded {secret}")

        out = io.StringIO()
        with mock.patch.object(appmod.client.models, "generate_content", side_effect=failing_generate), \
             contextlib.redirect_stdout(out):
            with appmod.app.test_client() as client:
                resp = client.post(
                    "/ask",
                    json={
                        "prompt": "Explain wave-particle duality",
                        "model": "gemini-4-hydrogen",
                        "thinking_level": "LOW",
                    },
                )

        self.assertEqual(resp.status_code, 504)
        data = resp.get_json()
        self.assertEqual(data["error_type"], "generation_timeout")
        self.assertTrue(data["retryable"])
        self.assertIsNotNone(data["request_id"])
        self.assertNotIn(secret, resp.get_data(as_text=True))
        self.assertNotIn(secret, out.getvalue())

        lines = _latency_lines(out.getvalue())
        gen_lines = [l for l in lines if _field(l, "stage") == "generation"]
        self.assertTrue(gen_lines)
        self.assertEqual(_field(gen_lines[-1], "endpoint"), "/ask")
        self.assertEqual(_field(gen_lines[-1], "success"), "false")
        self.assertEqual(_field(gen_lines[-1], "model"), "gemini-4-hydrogen")
        self.assertEqual(_field(gen_lines[-1], "selected_model"), "gemini-4-hydrogen")
        self.assertEqual(_field(gen_lines[-1], "thinking_level"), "LOW")
        self.assertIn(_field(gen_lines[-1], "error_type"), ("TimeoutError", "SanitizedProviderError"))
        self.assertEqual(_field(gen_lines[-1], "error_category"), "timeout")

        total = [l for l in lines if _field(l, "stage") == "total_duration"]
        self.assertTrue(total)
        self.assertEqual(_field(total[-1], "success"), "false")
        self.assertEqual(_field(total[-1], "status"), "504")
        self.assertEqual(_field(total[-1], "model"), "gemini-4-hydrogen")
        self.assertEqual(_field(total[-1], "error_category"), "generation_timeout")
        self.assertEqual(_field(total[-1], "request_id"), data["request_id"])

    def test_provider_busy_returns_safe_503(self):
        def failing_generate(model, contents, config):
            raise FakeApiError(503, "service unavailable SECRET_BUSY_DETAIL")

        out = io.StringIO()
        with mock.patch.object(appmod.client.models, "generate_content", side_effect=failing_generate), \
             contextlib.redirect_stdout(out):
            with appmod.app.test_client() as client:
                resp = client.post("/ask", json={"prompt": "hi"})

        self.assertEqual(resp.status_code, 503)
        data = resp.get_json()
        self.assertEqual(data["error_type"], "model_busy")
        self.assertTrue(data["retryable"])
        self.assertNotIn("SECRET_BUSY_DETAIL", resp.get_data(as_text=True))
        self.assertNotIn("SECRET_BUSY_DETAIL", out.getvalue())

    def test_provider_auth_failure_is_safe_and_useful(self):
        def failing_generate(model, contents, config):
            raise FakeApiError(401, "API key invalid SECRET_AUTH_DETAIL")

        out = io.StringIO()
        with mock.patch.object(appmod.client.models, "generate_content", side_effect=failing_generate), \
             contextlib.redirect_stdout(out):
            with appmod.app.test_client() as client:
                resp = client.post("/ask", json={"prompt": "hi"})

        self.assertEqual(resp.status_code, 503)
        data = resp.get_json()
        self.assertEqual(data["error_type"], "ai_service_auth_error")
        self.assertFalse(data["retryable"])
        self.assertNotIn("SECRET_AUTH_DETAIL", resp.get_data(as_text=True))
        self.assertNotIn("SECRET_AUTH_DETAIL", out.getvalue())
        self.assertIsNotNone(data["request_id"])

    def test_provider_bad_request_does_not_silently_switch_model(self):
        calls = []

        def failing_generate(model, contents, config):
            calls.append(model)
            raise FakeApiError(400, "invalid argument SECRET_BAD_REQUEST")

        out = io.StringIO()
        with mock.patch.object(appmod.client.models, "generate_content", side_effect=failing_generate), \
             contextlib.redirect_stdout(out):
            with appmod.app.test_client() as client:
                resp = client.post(
                    "/ask",
                    json={"prompt": "hi", "model": "gemini-4-hydrogen"},
                )

        self.assertEqual(resp.status_code, 400)
        data = resp.get_json()
        self.assertEqual(data["error_type"], "invalid_model_configuration")
        self.assertFalse(data["retryable"])
        self.assertEqual(calls, ["gemini-4-hydrogen"])
        self.assertNotIn("SECRET_BAD_REQUEST", out.getvalue())

    def test_thought_only_response_returns_502_and_logs_generation_failure(self):
        out = io.StringIO()
        with mock.patch.object(
            appmod.client.models,
            "generate_content",
            return_value=_thought_only_response(),
        ), contextlib.redirect_stdout(out):
            with appmod.app.test_client() as client:
                resp = client.post(
                    "/ask",
                    json={"prompt": "hi", "model": "gemini-4-hydrogen"},
                )

        self.assertEqual(resp.status_code, 502)
        data = resp.get_json()
        self.assertEqual(data["error_type"], "empty_response")
        self.assertTrue(data["retryable"])
        self.assertNotIn("Traceback", resp.get_data(as_text=True))
        self.assertNotIn("internal reasoning", resp.get_data(as_text=True))
        self.assertNotIn("internal reasoning", out.getvalue())

        lines = _latency_lines(out.getvalue())
        gen_lines = [l for l in lines if _field(l, "stage") == "generation"]
        self.assertTrue(gen_lines)
        self.assertEqual(_field(gen_lines[-1], "success"), "false")
        self.assertEqual(_field(gen_lines[-1], "error_category"), "empty")
        total = [l for l in lines if _field(l, "stage") == "total_duration"]
        self.assertTrue(total)
        self.assertEqual(_field(total[-1], "status"), "502")
        self.assertEqual(_field(total[-1], "success"), "false")

    def test_validation_failure_logs_failure_and_total_status(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            with appmod.app.test_client() as client:
                resp = client.post("/ask", json={"prompt": ""})

        self.assertEqual(resp.status_code, 400)
        lines = _latency_lines(out.getvalue())
        validation = [l for l in lines if _field(l, "stage") == "validation"]
        self.assertTrue(validation)
        self.assertEqual(_field(validation[-1], "success"), "false")
        self.assertEqual(_field(validation[-1], "endpoint"), "/ask")
        total = [l for l in lines if _field(l, "stage") == "total_duration"]
        self.assertTrue(total)
        self.assertEqual(_field(total[-1], "status"), "400")
        self.assertEqual(_field(total[-1], "success"), "false")

    def test_success_latency_logs_do_not_expose_user_or_attachment_content(self):
        prompt_sentinel = "PRIVATE_PROMPT_SENTINEL_123"
        history_sentinel = "PRIVATE_HISTORY_SENTINEL_456"
        attachment_b64 = base64.b64encode(b"PRIVATE_ATTACHMENT_SENTINEL_789").decode("ascii")
        captured = {}

        def fake_generate(model, contents, config):
            captured["config"] = config
            return FakeResponse("answer")

        out = io.StringIO()
        with mock.patch.object(appmod.client.models, "generate_content", side_effect=fake_generate), \
             contextlib.redirect_stdout(out):
            with appmod.app.test_client() as client:
                resp = client.post(
                    "/ask",
                    json={
                        "prompt": prompt_sentinel,
                        "model": "gemini-4-hydrogen",
                        "thinking_level": "HIGH",
                        "history": [
                            {"role": "user", "text": history_sentinel},
                            {"role": "assistant", "text": history_sentinel},
                        ],
                        "files": [{"fileData": attachment_b64, "fileMime": "image/png"}],
                    },
                )

        self.assertEqual(resp.status_code, 200)
        output = out.getvalue()
        for secret in (
            prompt_sentinel,
            history_sentinel,
            attachment_b64,
            "PRIVATE_ATTACHMENT_SENTINEL_789",
        ):
            self.assertNotIn(secret, output)

        lines = _latency_lines(output)
        stages = {_field(l, "stage") for l in lines}
        self.assertTrue(
            {"validation", "prompt_construction", "generation", "total_duration"}.issubset(stages)
        )
        gen_lines = [l for l in lines if _field(l, "stage") == "generation"]
        self.assertEqual(_field(gen_lines[-1], "success"), "true")
        self.assertEqual(_field(gen_lines[-1], "selected_model"), "gemini-4-hydrogen")
        self.assertEqual(_field(gen_lines[-1], "thinking_level"), "HIGH")
        total = [l for l in lines if _field(l, "stage") == "total_duration"]
        self.assertEqual(_field(total[-1], "status"), "200")
        self.assertEqual(_field(total[-1], "success"), "true")


class TestAskDocsPreserved(_RateLimitReset):
    def test_ask_docs_still_generates_with_citations_and_model_settings(self):
        captured = {}

        def fake_generate(model, contents, config):
            captured["model"] = model
            captured["config"] = config
            return FakeResponse("Grounded answer (Unit1.pdf, p. 1).")

        hits = [{"source": "Unit1.pdf", "page": 1, "text": "context"}]
        with mock.patch.object(appmod, "plan_request", return_value=_docs_plan()), \
             mock.patch.object(appmod, "select_diagram", return_value=None), \
             mock.patch.object(gen, "retrieve", return_value=hits), \
             mock.patch.object(gen.client.models, "generate_content", side_effect=fake_generate):
            with appmod.app.test_client() as client:
                resp = client.post(
                    "/ask-docs",
                    json={
                        "prompt": "What is a Zener diode?",
                        "model": "gemini-4-hydrogen",
                        "thinking_level": "HIGH",
                    },
                )

        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn("Unit1.pdf p.1", data["sources"])
        self.assertEqual(data["model"], "gemini-4-hydrogen")
        self.assertEqual(captured["model"], "gemini-4-hydrogen")
        self.assertEqual(captured["config"].thinking_config.thinking_level, "HIGH")
        self.assertGreaterEqual(
            captured["config"].max_output_tokens,
            gen.GEMINI4_MIN_OUTPUT_TOKENS,
        )
        self.assertGreaterEqual(captured["config"].http_options.timeout, 20000)
        self.assertLessEqual(captured["config"].http_options.timeout, 20000)


if __name__ == "__main__":
    unittest.main()
