"""Tests for the centralized Gemini model registry and Gemini 4 integration.

Run with::

    python -m unittest tests.test_model_registry -v

All external Gemini / Groq calls are mocked; no real API quota is consumed.
"""

import os
import sys
import unittest
from unittest import mock

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import model_registry as reg
import step5_generate
import visual_search
import app as appmod
from google.genai import types


GEMINI4_IDS = ["gemini-4-hydrogen"]
REMOVED_IDS = ["gemini-4-neon", "gemini-4-carbon", "gemini-4-argon"]
GEMINI3_IDS = ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]


class FakeResponse:
    def __init__(self, text):
        self.text = text


class FakeApiError(Exception):
    """Mimics a google-genai API error carrying an HTTP-like ``code``."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _plan(intent="answer"):
    return {
        "intent": intent,
        "topics": ["semiconductor"],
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


class _RateLimitReset:
    """Clear the module-level rate limiter so endpoint tests don't interfere."""

    def setUp(self):
        appmod.request_log.clear()
        self.addCleanup(appmod.request_log.clear)


# 1 / 2 / 8 / 10 -- registry-level validation
class TestRegistryValidation(unittest.TestCase):
    def test_all_gemini4_ids_valid(self):
        for mid in GEMINI4_IDS:
            self.assertTrue(reg.is_valid_model(mid), mid)

    def test_invalid_ids_rejected(self):
        for bad in ["gemini-9", "gemini-4-live", "", "gpt-4", "gemini-4-cyber"]:
            self.assertFalse(reg.is_valid_model(bad), bad)

    def test_gemini3_selections_still_valid(self):
        for mid in GEMINI3_IDS:
            self.assertTrue(reg.is_valid_model(mid), mid)

    def test_default_is_hydrogen(self):
        self.assertEqual(reg.default_model_id(), "gemini-4-hydrogen")

    def test_gemini4_default_thinking_is_medium(self):
        # MEDIUM avoids exhausting the output budget on reasoning by default.
        for mid in GEMINI4_IDS:
            self.assertEqual(reg.default_thinking_level(mid), "MEDIUM", mid)

    def test_thinking_levels_are_model_specific(self):
        self.assertIn("XHIGH", reg.thinking_levels_for("gemini-4-hydrogen"))
        # Gemini 3.8 Flash does not support XHIGH.
        self.assertNotIn("XHIGH", reg.thinking_levels_for("gemini-3.8-flash"))
        # Invalid level normalises to the model default, never an unsupported one.
        self.assertEqual(reg.normalize_thinking_level("gemini-3.8-flash", "XHIGH"), "MEDIUM")
        self.assertEqual(reg.normalize_thinking_level("gemini-4-hydrogen", "xhigh"), "XHIGH")
        self.assertFalse(reg.is_valid_thinking_level("gemini-3.8-flash", "XHIGH"))

    def test_removed_models_are_rejected(self):
        for mid in REMOVED_IDS:
            self.assertFalse(reg.is_valid_model(mid), mid)
            self.assertNotIn(mid, reg.allowed_model_ids())

    def test_gemini4_ignores_sampling_params(self):
        for mid in GEMINI4_IDS:
            self.assertFalse(reg.supports_sampling_params(mid), mid)
        # Gemini 3 keeps sampling params.
        self.assertTrue(reg.supports_sampling_params("gemini-3.6-flash"))

    def test_text_only_models_exclude_gemini4(self):
        text_only = set(reg.text_only_model_ids())
        for mid in GEMINI4_IDS:
            self.assertNotIn(mid, text_only)
            self.assertTrue(reg.supports_images(mid))


# 3 -- frontend selector contains all four models, grouped
class TestFrontendSelector(unittest.TestCase):
    def test_home_lists_all_models_grouped(self):
        with appmod.app.test_client() as client:
            resp = client.get("/")
            self.assertEqual(resp.status_code, 200)
            html = resp.get_data(as_text=True)
        for mid in GEMINI4_IDS + GEMINI3_IDS:
            self.assertIn(mid, html, mid)
        self.assertIn("Gemini 4", html)
        self.assertIn("Gemini 3", html)
        self.assertIn("thinkingSelect", html)
        self.assertIn("modelRegistryData", html)


# 4 -- selected model reaches the direct generation endpoint
class TestAskEndpoint(_RateLimitReset, unittest.TestCase):
    def test_selected_model_passed_to_sdk(self):
        captured = {}

        def fake_generate(model, contents, config):
            captured["model"] = model
            captured["config"] = config
            return FakeResponse("ok")

        with mock.patch.object(appmod.client.models, "generate_content", side_effect=fake_generate):
            with appmod.app.test_client() as client:
                resp = client.post("/ask", json={"prompt": "hi", "model": "gemini-4-hydrogen",
                                                 "thinking_level": "HIGH"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(captured["model"], "gemini-4-hydrogen")
        self.assertEqual(captured["config"].thinking_config.thinking_level, "HIGH")

    def test_invalid_model_rejected(self):
        with appmod.app.test_client() as client:
            resp = client.post("/ask", json={"prompt": "hi", "model": "gemini-9"})
        self.assertEqual(resp.status_code, 400)

    def test_removed_model_rejected(self):
        with appmod.app.test_client() as client:
            resp = client.post("/ask", json={"prompt": "hi", "model": "gemini-4-carbon"})
        self.assertEqual(resp.status_code, 400)

    def test_gemini4_request_has_no_temperature(self):
        captured = {}

        def fake_generate(model, contents, config):
            captured["config"] = config
            return FakeResponse("ok")

        with mock.patch.object(appmod.client.models, "generate_content", side_effect=fake_generate):
            with appmod.app.test_client() as client:
                client.post("/ask", json={"prompt": "hi", "model": "gemini-4-hydrogen"})
        self.assertIsNone(captured["config"].temperature)


# 5 -- selected model reaches the RAG pipeline
class TestRagPipelineModel(_RateLimitReset, unittest.TestCase):
    def test_answer_routed_uses_selected_model(self):
        captured = {}

        def fake_generate(model, contents, config):
            captured["model"] = model
            return FakeResponse("answer")

        hits = [{"source": "Unit1.pdf", "page": 1, "text": "context"}]
        with mock.patch.object(step5_generate, "retrieve", return_value=hits), \
             mock.patch.object(step5_generate.client.models, "generate_content", side_effect=fake_generate):
            text, _ = step5_generate.answer_routed(
                "q", _plan(), model="gemini-4-hydrogen", thinking_level="LOW"
            )
        self.assertEqual(text, "answer")
        self.assertEqual(captured["model"], "gemini-4-hydrogen")

    def test_ask_docs_uses_selected_model(self):
        captured = {}

        def fake_generate(model, contents, config):
            captured["model"] = model
            return FakeResponse("answer")

        hits = [{"source": "Unit1.pdf", "page": 1, "text": "context"}]
        with mock.patch.object(appmod, "plan_request", return_value=_plan()), \
             mock.patch.object(appmod, "select_diagram", return_value=None), \
             mock.patch.object(step5_generate, "retrieve", return_value=hits), \
             mock.patch.object(step5_generate.client.models, "generate_content", side_effect=fake_generate):
            with appmod.app.test_client() as client:
                resp = client.post("/ask-docs", json={"prompt": "q", "model": "gemini-4-hydrogen",
                                                      "thinking_level": "HIGH"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(captured["model"], "gemini-4-hydrogen")


# 6 / 7 -- image compatibility
class TestImageCompatibility(unittest.TestCase):
    def test_gemini4_image_request_has_no_temperature(self):
        captured = {}

        def fake_generate(model, contents, config):
            captured["config"] = config
            captured["contents"] = contents
            return FakeResponse("answer")

        files = [{"fileData": "aGVsbG8=", "fileMime": "image/png"}]
        hits = [{"source": "Unit1.pdf", "page": 1, "text": "context"}]
        with mock.patch.object(step5_generate, "retrieve", return_value=hits), \
             mock.patch.object(step5_generate.client.models, "generate_content", side_effect=fake_generate):
            step5_generate.answer_routed("q", _plan(), model="gemini-4-hydrogen", files=files)
        self.assertIsNone(captured["config"].temperature)

    def test_text_only_model_retries_without_image(self):
        calls = []

        def fake_generate(model, contents, config):
            calls.append(contents)
            if len(calls) == 1:
                raise FakeApiError(400, "this model does not support image input")
            return FakeResponse("answer")

        files = [{"fileData": "aGVsbG8=", "fileMime": "image/png"}]
        hits = [{"source": "Unit1.pdf", "page": 1, "text": "context"}]
        with mock.patch.object(step5_generate, "retrieve", return_value=hits), \
             mock.patch.object(step5_generate.client.models, "generate_content", side_effect=fake_generate):
            text, _ = step5_generate.answer_routed(
                "q", _plan(), model="gemini-3.5-flash-lite", files=files
            )
        self.assertEqual(text, "answer")
        self.assertEqual(len(calls), 2)
        # Second attempt must be the bare prompt string (no image parts).
        self.assertIsInstance(calls[1], str)


# 9 -- access errors never trigger a silent model switch
class TestAccessErrorNoFallback(_RateLimitReset, unittest.TestCase):
    def test_403_names_model_and_does_not_retry(self):
        calls = []

        def fake_generate(model, contents, config):
            calls.append(model)
            raise FakeApiError(403, "permission denied for this model")

        hits = [{"source": "Unit1.pdf", "page": 1, "text": "context"}]
        with mock.patch.object(appmod, "plan_request", return_value=_plan()), \
             mock.patch.object(step5_generate, "retrieve", return_value=hits), \
             mock.patch.object(step5_generate.client.models, "generate_content", side_effect=fake_generate):
            with appmod.app.test_client() as client:
                resp = client.post("/ask-docs", json={"prompt": "q", "model": "gemini-4-hydrogen"})
        self.assertEqual(resp.status_code, 403)
        data = resp.get_json()
        self.assertEqual(data["error_type"], "model_access_denied")
        self.assertIn("gemini-4-hydrogen", data["error"])
        # Exactly one attempt: no silent fallback to another model.
        self.assertEqual(calls, ["gemini-4-hydrogen"])

    def test_404_model_not_found(self):
        def fake_generate(model, contents, config):
            raise FakeApiError(404, "model not found")

        with mock.patch.object(appmod.client.models, "generate_content", side_effect=fake_generate):
            with appmod.app.test_client() as client:
                resp = client.post("/ask", json={"prompt": "hi", "model": "gemini-4-hydrogen"})
        self.assertEqual(resp.status_code, 404)
        self.assertEqual(resp.get_json()["error_type"], "model_not_found")


# 11 -- RAG citation validation still works
class TestCitationValidationStillWorks(unittest.TestCase):
    def test_answer_key_citation_checked(self):
        spec = {"count": 1, "question_types": ["short"], "bloom_levels": ["remember"]}
        hits = [{"source": "Unit1.pdf", "page": 3, "text": "x"}]
        good = ("**Q1. [Remember | short]**\n\n## Answer Key\n\n**Q1.**\n"
                "- **Correct Answer:** a\n- **Explanation:** because (Unit1.pdf, p. 3)\n"
                "- Source: Unit1.pdf, p. 3")
        issues = step5_generate._validate_question_output(good, spec, hits)
        self.assertEqual(issues, [])


# 12 -- visual system independent of answer-model selection
class TestVisualIndependence(unittest.TestCase):
    def test_rerank_default_independent_of_answer_model(self):
        # The visual rerank model is configured separately and is not the
        # answer-model default.
        self.assertEqual(visual_search.DEFAULT_RERANK_MODEL, "gemini-3.6-flash")
        self.assertNotEqual(visual_search.DEFAULT_RERANK_MODEL, reg.default_model_id())

    def test_gemini4_allowed_as_rerank_model(self):
        # Hydrogen is multimodal and must be accepted by the reranker.
        self.assertTrue(visual_search._model_supports_images("gemini-4-hydrogen"))
        # Text-only lite models remain refused.
        self.assertFalse(visual_search._model_supports_images("gemini-3.5-flash-lite"))

    def test_embedding_model_unchanged(self):
        # Answer-model changes must not touch the embedding model.
        from step4_retrieve import EMBED_MODEL
        self.assertEqual(EMBED_MODEL, "gemini-embedding-2")


# --- Empty-response guard (Gemini 4 thinking vs output budget) -------------
def _thought_only_response(finish_reason=types.FinishReason.MAX_TOKENS):
    part = types.Part(text="internal reasoning", thought=True)
    cand = types.Candidate(
        content=types.Content(role="model", parts=[part]),
        finish_reason=finish_reason,
    )
    return types.GenerateContentResponse(candidates=[cand])


class TestEmptyResponseGuard(unittest.TestCase):
    def test_extract_skips_thought_parts(self):
        visible = types.Part(text="visible answer")
        hidden = types.Part(text="secret reasoning", thought=True)
        cand = types.Candidate(
            content=types.Content(role="model", parts=[hidden, visible]),
            finish_reason=types.FinishReason.STOP,
        )
        resp = types.GenerateContentResponse(candidates=[cand])
        self.assertEqual(step5_generate.extract_response_text(resp), "visible answer")

    def test_raises_on_thought_only_response(self):
        resp = _thought_only_response()
        with self.assertRaises(step5_generate.EmptyResponseError) as ctx:
            step5_generate.response_text_or_raise(resp, "gemini-4-hydrogen")
        self.assertEqual(ctx.exception.model, "gemini-4-hydrogen")
        self.assertTrue(ctx.exception.empty_response)

    def test_returns_text_when_present(self):
        cand = types.Candidate(
            content=types.Content(role="model", parts=[types.Part(text="answer")]),
            finish_reason=types.FinishReason.STOP,
        )
        resp = types.GenerateContentResponse(candidates=[cand])
        self.assertEqual(
            step5_generate.response_text_or_raise(resp, "gemini-4-hydrogen"), "answer"
        )


class TestGemini4OutputBudget(unittest.TestCase):
    def test_gemini4_output_floor_applied(self):
        cfg = step5_generate._build_config(
            "gemini-4-hydrogen", 0.2, 1800, 90000, thinking_level="MEDIUM"
        )
        self.assertGreaterEqual(
            cfg.max_output_tokens, step5_generate.GEMINI4_MIN_OUTPUT_TOKENS
        )

    def test_gemini3_output_not_floored(self):
        cfg = step5_generate._build_config("gemini-3.6-flash", 0.2, 1800, 90000)
        self.assertEqual(cfg.max_output_tokens, 1800)


class TestEmptyResponseEndpoint(_RateLimitReset, unittest.TestCase):
    def test_ask_empty_returns_502_not_200(self):
        with mock.patch.object(
            appmod.client.models, "generate_content",
            return_value=_thought_only_response(),
        ):
            with appmod.app.test_client() as client:
                resp = client.post(
                    "/ask", json={"prompt": "hi", "model": "gemini-4-hydrogen"}
                )
        self.assertEqual(resp.status_code, 502)
        self.assertEqual(resp.get_json()["error_type"], "empty_response")

    def test_ask_docs_empty_returns_502(self):
        hits = [{"source": "Unit5.pdf", "page": 1, "text": "context"}]
        with mock.patch.object(appmod, "plan_request", return_value=_plan()), \
             mock.patch.object(appmod, "select_diagram", return_value=None), \
             mock.patch.object(step5_generate, "retrieve", return_value=hits), \
             mock.patch.object(
                 step5_generate.client.models, "generate_content",
                 return_value=_thought_only_response(),
             ):
            with appmod.app.test_client() as client:
                resp = client.post(
                    "/ask-docs", json={"prompt": "q", "model": "gemini-4-hydrogen"}
                )
        self.assertEqual(resp.status_code, 502)
        self.assertEqual(resp.get_json()["error_type"], "empty_response")


if __name__ == "__main__":
    unittest.main()