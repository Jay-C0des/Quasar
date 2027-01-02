"""Offline regression tests for the Phase 1 latency optimisation pass.

All provider calls are mocked; no real Gemini/Groq quota is consumed.
"""

import base64
import contextlib
import io
import json
import os
import re
import sys
import threading
import time
import unittest
from unittest import mock

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import ai_gateway as gw
import app as appmod
import latency
import model_registry as reg
import step3_route as route
import step4_retrieve as sr
import step5_generate as gen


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


def _plan(intent="answer", question_spec=None):
    return {
        "intent": intent,
        "topics": ["semiconductors"],
        "style": "standard",
        "routed": True,
        "retrieval_queries": None,
        "explicit_sources": [],
        "explicit_units": [],
        "missing_unit_sources": [],
        "unit_only_request": False,
        "question_spec": question_spec,
        "format_notes": "",
    }


class TestDeterministicPlannerFastPath(unittest.TestCase):
    ELIGIBLE = (
        "Explain wave-particle duality.",
        "What is a Zener diode?",
        "Compare intrinsic and extrinsic semiconductors.",
    )

    def setUp(self):
        self._orig_counter = route.router_fallback_routings
        route.router_fallback_routings = 0

    def tearDown(self):
        route.router_fallback_routings = self._orig_counter
        route._reset_groq_client()

    def test_ordinary_queries_use_fast_path_without_router(self):
        fake_groq = mock.MagicMock()
        with mock.patch.object(route, "Groq", fake_groq), \
             mock.patch.object(route, "_get_groq_client", side_effect=AssertionError("router constructed")):
            for question in self.ELIGIBLE:
                with self.subTest(question=question):
                    self.assertTrue(route.is_deterministic_fast_path(question))
                    plan = route.plan_request(question, "auto", [])
                    self.assertTrue(plan["routed"])
                    self.assertEqual(plan["intent"], "answer")
                    self.assertEqual(plan["planner"], "deterministic_fast_path")
                    self.assertTrue(plan["topics"])
                    self.assertTrue(plan["retrieval_queries"])
                    self.assertIn("explicit_units", plan)
                    self.assertIn("explicit_sources", plan)
                    self.assertIn("question_spec", plan)
        self.assertEqual(route.router_fallback_routings, 0)
        fake_groq.assert_not_called()

    def test_compare_extracts_two_topics_and_queries(self):
        plan = route.deterministic_plan("Compare intrinsic and extrinsic semiconductors.")
        self.assertEqual(
            plan["topics"],
            ["intrinsic semiconductors", "extrinsic semiconductors"],
        )
        self.assertEqual(
            plan["retrieval_queries"],
            ["intrinsic semiconductors", "extrinsic semiconductors"],
        )

    def test_ambiguous_followups_and_complex_requests_stay_on_ai_planner(self):
        class CountingGroq:
            init_count = 0
            create_count = 0

            def __init__(self, **kwargs):
                CountingGroq.init_count += 1
                outer = self

                class _Completions:
                    @staticmethod
                    def create(**call_kwargs):
                        CountingGroq.create_count += 1
                        msg = type("Msg", (), {
                            "content": '{"intent":"answer","topics":["topic"],'
                                       '"retrieval_queries":["topic"],"style":"standard"}'
                        })()
                        choice = type("Choice", (), {"message": msg})()
                        return type("Resp", (), {"choices": [choice]})()

                class _Chat:
                    completions = _Completions()

                self.chat = _Chat()

        ineligible = [
            "Explain that again",
            "Make it harder",
            "What about it?",
            "Explain this in a table",
            "Compare that with the previous one",
            "Explain wave-particle duality and also connect it to the photoelectric effect.",
            "Generate 5 hard numerical questions from Unit 4",
            "Summarize all course PDFs",
            "Why does a Zener diode break down?",
        ]
        for question in ineligible:
            with self.subTest(question=question):
                self.assertFalse(route.is_deterministic_fast_path(question))

        for question in ineligible:
            with self.subTest(question=question):
                with mock.patch.object(route, "Groq", CountingGroq):
                    route._reset_groq_client()
                    plan = route.plan_request(
                        question, "auto",
                        history=[{"role": "user", "text": "previous topic"}],
                    )
                self.assertTrue(plan["routed"])
                self.assertNotEqual(plan.get("planner"), "deterministic_fast_path")
        self.assertGreaterEqual(CountingGroq.create_count, len(ineligible) - 1)

    def test_fast_path_applies_units_sources_style_and_history(self):
        indexed = sorted(route.UNIT_SOURCE_MAP.values())
        with mock.patch.object(route, "list_sources", return_value=indexed), \
             mock.patch.object(route, "Groq", mock.MagicMock()):
            plan = route.plan_request(
                "Explain quantum superposition in Unit 4.",
                "eli5",
                [{"role": "user", "text": "Earlier we discussed Unit 2 lasers."}],
            )
        self.assertEqual(plan["style"], "eli5")
        self.assertEqual(plan["explicit_units"], [4])
        self.assertEqual(plan["explicit_sources"], ["Unit4_Quantum_Computing.pdf"])
        self.assertEqual(plan["missing_unit_sources"], [])
        self.assertEqual(plan["topics"], ["quantum superposition"])
        self.assertTrue(plan["routed"])

    def test_fast_path_reports_missing_unit_source(self):
        with mock.patch.object(route, "list_sources", return_value=["Unit1_Semiconductor.pdf"]):
            plan = route.plan_request("Explain superposition in Unit 4.", "auto", [])
        self.assertEqual(plan["explicit_units"], [4])
        self.assertEqual(plan["explicit_sources"], [])
        self.assertEqual(plan["missing_unit_sources"], ["Unit4_Quantum_Computing.pdf"])

    def test_fast_path_keeps_explicit_style_and_validates_via_clean(self):
        plan = route.deterministic_plan("What is a Zener diode?", ui_style="exam")
        self.assertEqual(plan["style"], "exam")
        self.assertEqual(plan["question_spec"], None)
        self.assertEqual(plan["format_notes"], "")
        self.assertEqual(plan["topics"], ["Zener diode"])


class TestEmbeddingCache(unittest.TestCase):
    class _FakeEmbedResponse:
        def __init__(self, vectors):
            self.embeddings = [type("E", (), {"values": list(v)})() for v in vectors]

    def setUp(self):
        self._orig_size = sr.EMBED_CACHE_SIZE
        self._orig_model = sr.EMBED_MODEL
        sr.EMBED_CACHE_SIZE = 16
        sr.clear_embedding_cache(reset_stats=True)

    def tearDown(self):
        sr.EMBED_CACHE_SIZE = self._orig_size
        sr.EMBED_MODEL = self._orig_model
        sr.clear_embedding_cache(reset_stats=True)
        sr._state = {}
        sr._lexical = {}

    def _mock_embed(self, calls):
        def fake_embed_content(model, contents, config):
            calls.append({"model": model, "contents": contents, "config": config})
            vectors = []
            for index, content in enumerate(contents):
                text = content.parts[0].text
                # Deterministic vector unique per text.
                seed = float(sum(ord(ch) for ch in text) % 97 + 1)
                vectors.append([seed, float(index + 1), 1.0])
            return self._FakeEmbedResponse(vectors)

        return fake_embed_content

    def test_second_lookup_hits_cache_and_avoids_api(self):
        calls = []
        with mock.patch.object(sr.client.models, "embed_content", side_effect=self._mock_embed(calls)):
            first = sr.embed_queries(["Zener diode"])
            second = sr.embed_queries(["Zener diode"])
        self.assertEqual(len(calls), 1)
        np.testing.assert_allclose(first[0], second[0])
        stats = sr.embedding_cache_stats()
        self.assertEqual(stats["api_calls"], 1)
        self.assertEqual(stats["hits"], 1)
        self.assertEqual(stats["misses"], 1)

    def test_normalization_and_duplicate_elimination_in_batch(self):
        calls = []
        with mock.patch.object(sr.client.models, "embed_content", side_effect=self._mock_embed(calls)):
            vectors = sr.embed_queries(["  Zener   Diode ", "zener diode", "Other topic"])
        self.assertEqual(len(calls), 1)
        # Case/whitespace variants collapse to two unique API inputs, while the
        # original text is preserved for the actual embedding call.
        self.assertEqual(len(calls[0]["contents"]), 2)
        sent = [c.parts[0].text for c in calls[0]["contents"]]
        self.assertTrue(any("Zener   Diode" in text for text in sent))
        self.assertEqual(len(vectors), 3)
        np.testing.assert_allclose(vectors[0], vectors[1])
        self.assertEqual(sr.embedding_cache_stats()["misses"], 2)

    def test_cache_is_bounded_with_lru_eviction(self):
        sr.EMBED_CACHE_SIZE = 2
        calls = []
        with mock.patch.object(sr.client.models, "embed_content", side_effect=self._mock_embed(calls)):
            sr.embed_queries(["one"])
            sr.embed_queries(["two"])
            sr.embed_queries(["three"])
            self.assertEqual(sr._EMBED_CACHE.size(), 2)
            self.assertEqual(sr.embedding_cache_stats()["evictions"], 1)
            sr.embed_queries(["one"])
        self.assertEqual(len(calls), 4)

    def test_model_configuration_change_invalidates_cache(self):
        calls = []
        with mock.patch.object(sr.client.models, "embed_content", side_effect=self._mock_embed(calls)):
            sr.embed_queries(["Zener diode"])
            sr.EMBED_MODEL = "different-embedding-model"
            sr.embed_queries(["Zener diode"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1]["model"], "different-embedding-model")
        self.assertEqual(sr._EMBED_CACHE.size(), 1)

    def test_zero_cache_size_disables_storage(self):
        sr.EMBED_CACHE_SIZE = 0
        calls = []
        with mock.patch.object(sr.client.models, "embed_content", side_effect=self._mock_embed(calls)):
            sr.embed_queries(["Zener diode"])
            sr.embed_queries(["Zener diode"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(sr._EMBED_CACHE.size(), 0)

    def test_concurrent_access_is_thread_safe(self):
        sr.EMBED_CACHE_SIZE = 8
        calls = []
        lock = threading.Lock()

        def fake_embed_content(model, contents, config):
            with lock:
                calls.append(len(contents))
            return self._FakeEmbedResponse([[1.0, 0.0, 0.0] for _ in contents])

        errors = []
        results = {}
        barrier = threading.Barrier(8)

        def worker(index):
            try:
                barrier.wait(timeout=5)
                results[index] = sr.embed_queries([f"query {index}"])[0]
            except Exception as exc:  # pragma: no cover - asserted below
                errors.append(exc)

        with mock.patch.object(sr.client.models, "embed_content", side_effect=fake_embed_content):
            threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(5)
            self.assertEqual(errors, [])
            self.assertEqual(len(results), 8)
            self.assertEqual(sr._EMBED_CACHE.size(), 8)
            self.assertEqual(len(calls), 8)
            # Concurrent reads of prefilled keys do not hit the API.
            def reader(index):
                results[f"hit{index}"] = sr.embed_queries(["query 0"])[0]

            threads = [threading.Thread(target=reader, args=(i,)) for i in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(5)
        self.assertEqual(len(calls), 8)
        self.assertGreaterEqual(sr.embedding_cache_stats()["hits"], 4)

    def test_retrieval_preserves_hybrid_results_and_citations_across_cache_hits(self):
        meta = [
            {
                "text": "A Zener diode operates in reverse breakdown with a sharp Zener voltage.",
                "source": "Unit1_Semiconductor.pdf",
                "page": 46,
            }
        ]
        vecs = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        sr._state = {"meta": meta, "vecs": vecs, "manifest": {"embed_model": sr.EMBED_MODEL}}
        sr._lexical = {}
        calls = []
        with mock.patch.object(sr.client.models, "embed_content", side_effect=self._mock_embed(calls)):
            first = sr.retrieve("Zener diode", k=1)
            second = sr.retrieve("Zener diode", k=1)
        self.assertEqual(len(calls), 1)
        self.assertEqual(first, second)
        self.assertEqual(first[0]["source"], "Unit1_Semiconductor.pdf")
        self.assertEqual(first[0]["page"], 46)


class TestProviderClientReuse(unittest.TestCase):
    def tearDown(self):
        route._reset_groq_client()

    def test_groq_client_constructed_once_and_reused(self):
        class CountingGroq:
            init_count = 0
            create_count = 0
            last_kwargs = None

            def __init__(self, **kwargs):
                CountingGroq.init_count += 1
                CountingGroq.last_kwargs = kwargs
                self.kwargs = kwargs

                class _Completions:
                    @staticmethod
                    def create(**call_kwargs):
                        CountingGroq.create_count += 1
                        msg = type("Msg", (), {
                            "content": '{"intent":"answer","topics":["lasers"],'
                                       '"retrieval_queries":["lasers"],"style":"standard"}'
                        })()
                        choice = type("Choice", (), {"message": msg})()
                        return type("Resp", (), {"choices": [choice]})()

                class _Chat:
                    completions = _Completions()

                self.chat = _Chat()

        message = "Explain that again and also make it shorter"
        with mock.patch.object(route, "Groq", CountingGroq), \
             mock.patch.dict(os.environ, {"GROQ_API_KEY": "test-key-one"}, clear=False):
            route._reset_groq_client()
            route.plan_request(message, "auto", [])
            route.plan_request(message, "auto", [])
            self.assertEqual(CountingGroq.init_count, 1)
            self.assertEqual(CountingGroq.create_count, 2)
            self.assertEqual(CountingGroq.last_kwargs["timeout"], 15.0)
            self.assertEqual(CountingGroq.last_kwargs["max_retries"], 0)
            self.assertEqual(CountingGroq.last_kwargs["api_key"], "test-key-one")

            with mock.patch.dict(os.environ, {"GROQ_API_KEY": "test-key-two"}, clear=False):
                route.plan_request(message, "auto", [])
            self.assertEqual(CountingGroq.init_count, 2)
            self.assertEqual(CountingGroq.last_kwargs["api_key"], "test-key-two")

    def test_generation_uses_process_level_client_without_reconstruction(self):
        hits = [{"source": "Unit1.pdf", "page": 1, "text": "context"}]
        original_client = gen.client
        with mock.patch.object(gw.genai, "Client", side_effect=AssertionError("client reconstructed")), \
             mock.patch.object(gen, "retrieve", return_value=hits), \
             mock.patch.object(gen.client.models, "generate_content", return_value=FakeResponse("answer")):
            text, _ = gen.answer_routed("q", _plan(), model="gemini-4-hydrogen")
        self.assertEqual(text, "answer")
        self.assertIs(gen.client, original_client)


class TestGenerationBudgetsAndThinking(unittest.TestCase):
    def test_task_budget_table_and_gemini4_safe_floor(self):
        self.assertEqual(gen._task_budget("answer"), 1800)
        self.assertEqual(gen._task_budget("answer", has_attachments=True), 4000)
        self.assertEqual(gen._task_budget("questions"), 3500)
        self.assertEqual(gen._task_budget("summary"), 3000)
        self.assertEqual(gen._task_budget("upload_interpretation"), 4000)
        for task, requested in (
            ("answer", 1800),
            ("questions", 3500),
            ("summary", 3000),
        ):
            with self.subTest(task=task):
                config = gen._build_config(
                    "gemini-4-hydrogen", 0.2, requested, 90000, thinking_level="HIGH"
                )
                self.assertGreaterEqual(config.max_output_tokens, gen.GEMINI4_MIN_OUTPUT_TOKENS)
                self.assertEqual(config.thinking_config.thinking_level, "HIGH")
                self.assertIsNone(config.temperature)

    def test_gemini3_uses_task_budget_without_gemini4_floor(self):
        config = gen._build_config(
            "gemini-3.8-flash", 0.2, gen._task_budget("answer"), 90000, thinking_level="HIGH"
        )
        self.assertEqual(config.max_output_tokens, 1800)
        self.assertEqual(config.thinking_config.thinking_level, "HIGH")
        self.assertEqual(config.temperature, 0.2)

    def test_selected_model_and_advanced_thinking_level_are_preserved(self):
        captured = {}
        hits = [{"source": "Unit1.pdf", "page": 1, "text": "context"}]

        def fake_generate(model, contents, config):
            captured["model"] = model
            captured["config"] = config
            return FakeResponse("derived answer")

        with mock.patch.object(gen, "retrieve", return_value=hits), \
             mock.patch.object(gen.client.models, "generate_content", side_effect=fake_generate):
            text, _ = gen.answer_routed(
                "Derive the Fermi-Dirac distribution", _plan(),
                model="gemini-4-hydrogen", thinking_level="HIGH",
            )
        self.assertEqual(text, "derived answer")
        self.assertEqual(captured["model"], "gemini-4-hydrogen")
        self.assertEqual(captured["config"].thinking_config.thinking_level, "HIGH")
        self.assertGreaterEqual(
            captured["config"].max_output_tokens, gen.GEMINI4_MIN_OUTPUT_TOKENS
        )

    def test_summary_and_question_tasks_use_budgets_and_keep_thinking(self):
        captured = {}

        def fake_generate(model, contents, config):
            captured["model"] = model
            captured["config"] = config
            return FakeResponse("summary text")

        hits = [{"source": "Unit1.pdf", "page": 1, "text": "context"}]
        with mock.patch.object(gen, "retrieve_all_documents", return_value=hits), \
             mock.patch.object(gen.client.models, "generate_content", side_effect=fake_generate):
            gen.answer_routed(
                "Summarize all course PDFs",
                {**_plan(intent="summarize_all_documents"), "style": "standard"},
                model="gemini-3.8-flash", thinking_level="MEDIUM",
            )
        self.assertEqual(captured["config"].max_output_tokens, gen.GENERATION_BUDGETS["summary"])
        self.assertEqual(captured["config"].thinking_config.thinking_level, "MEDIUM")

        spec = {
            "count": 2,
            "bloom_levels": ["apply"],
            "question_types": ["short"],
            "difficulty": "medium",
        }
        with mock.patch.object(gen, "retrieve", return_value=hits), \
             mock.patch.object(gen, "build_question_prompt", return_value="prompt"), \
             mock.patch.object(gen, "_validate_question_output", return_value=[]), \
             mock.patch.object(gen, "client") as fake_client:
            fake_client.models.generate_content.return_value = FakeResponse("questions")
            gen.answer_routed(
                "Generate 2 questions",
                _plan(intent="generate_questions", question_spec=spec),
                model="gemini-3.8-flash", thinking_level="MEDIUM",
            )
        config = fake_client.models.generate_content.call_args.kwargs["config"]
        self.assertEqual(config.max_output_tokens, gen.GENERATION_BUDGETS["questions"])
        self.assertEqual(config.thinking_config.thinking_level, "MEDIUM")


class TestGatewayFallbackInstrumentationAndBounds(unittest.TestCase):
    def setUp(self):
        gw._HEALTH.clear()
        gw._PROBE_IN_FLIGHT.clear()
        gw._LAST_RECOVERY.clear()
        self._orig_total = gw.TOTAL_TIMEOUT_MS
        self._orig_max_attempts = gw.MAX_ATTEMPTS

    def tearDown(self):
        gw.TOTAL_TIMEOUT_MS = self._orig_total
        gw.MAX_ATTEMPTS = self._orig_max_attempts
        gw._HEALTH.clear()
        gw._PROBE_IN_FLIGHT.clear()
        gw._LAST_RECOVERY.clear()

    def test_each_fallback_attempt_is_logged_with_order_and_success(self):
        calls = []

        def call_fn(model):
            calls.append(model)
            if model == "gemini-4-hydrogen":
                raise FakeApiError(429, "rate limit")
            return "ok"

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            result, used = gw.generate(
                call_fn,
                ["gemini-4-hydrogen", "gemini-3.8-flash"],
                min_tier=2,
                max_attempts=3,
            )
        self.assertEqual((result, used), ("ok", "gemini-3.8-flash"))
        lines = [l for l in _latency_lines(out.getvalue()) if _field(l, "stage") == "fallback_attempt"]
        self.assertEqual(len(lines), 2)
        self.assertEqual(_field(lines[0], "model"), "gemini-4-hydrogen")
        self.assertEqual(_field(lines[0], "selected_model"), "gemini-4-hydrogen")
        self.assertEqual(_field(lines[0], "attempt"), "1")
        self.assertEqual(_field(lines[0], "success"), "false")
        self.assertEqual(_field(lines[0], "error_kind"), "rate_limit")
        self.assertEqual(_field(lines[1], "model"), "gemini-3.8-flash")
        self.assertEqual(_field(lines[1], "attempt"), "2")
        self.assertEqual(_field(lines[1], "success"), "true")
        for line in _latency_lines(out.getvalue()):
            self.assertIsNotNone(_field(line, "request_id"))
            self.assertIsNotNone(_field(line, "endpoint"))
            self.assertIsNotNone(_field(line, "duration_ms"))

    def test_auth_failure_is_immediate_and_logged(self):
        calls = []

        def call_fn(model):
            calls.append(model)
            raise FakeApiError(401, "unauthorized")

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            with self.assertRaises(gw.SanitizedProviderError):
                gw.generate(
                    call_fn, ["gemini-4-hydrogen", "gemini-3.8-flash"],
                    min_tier=2, max_attempts=3,
                )
        self.assertEqual(calls, ["gemini-4-hydrogen"])
        lines = [l for l in _latency_lines(out.getvalue()) if _field(l, "stage") == "fallback_attempt"]
        self.assertEqual(len(lines), 1)
        self.assertEqual(_field(lines[0], "success"), "false")
        self.assertEqual(_field(lines[0], "error_kind"), "auth")

    def test_timeout_retries_with_backoff_then_falls_back(self):
        calls = []

        def call_fn(model):
            calls.append(model)
            if len(calls) == 1:
                raise FakeApiError(504, "deadline exceeded")
            return "recovered"

        with mock.patch.object(gw.time, "sleep") as fake_sleep:
            result, used = gw.generate(
                call_fn, ["gemini-4-hydrogen", "gemini-3.8-flash"],
                min_tier=2, max_attempts=3,
            )
        self.assertEqual((result, used), ("recovered", "gemini-3.8-flash"))
        fake_sleep.assert_called_once()

    def test_max_attempts_is_bounded_and_enforced(self):
        models = ["gemini-4-hydrogen"] * 12
        calls = []

        def call_fn(model):
            calls.append(model)
            raise FakeApiError(429, "rate limit")

        with self.assertRaises(gw.SanitizedProviderError):
            gw.generate(call_fn, models, min_tier=2, max_attempts=99)
        self.assertEqual(len(calls), 10)

    def test_optional_total_timeout_stops_between_attempts(self):
        gw.TOTAL_TIMEOUT_MS = 5
        calls = []

        def call_fn(model):
            calls.append(model)
            time.sleep(0.02)
            raise FakeApiError(429, "rate limit")

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            with self.assertRaises(gw.SanitizedProviderError):
                gw.generate(
                    call_fn, ["gemini-4-hydrogen", "gemini-3.8-flash"],
                    min_tier=2, max_attempts=3,
                )
        self.assertEqual(calls, ["gemini-4-hydrogen"])
        lines = _latency_lines(out.getvalue())
        budget = [l for l in lines if _field(l, "stage") == "fallback_budget"]
        self.assertEqual(len(budget), 1)
        self.assertEqual(_field(budget[0], "success"), "false")


class TestEndToEndTimingLogs(_RateLimitReset):
    def setUp(self):
        super().setUp()
        self._orig_embed_size = sr.EMBED_CACHE_SIZE
        sr.EMBED_CACHE_SIZE = 16
        sr.clear_embedding_cache(reset_stats=True)
        meta = [
            {
                "text": "A Zener diode operates in reverse breakdown with a sharp Zener voltage.",
                "source": "Unit1_Semiconductor.pdf",
                "page": 46,
            }
        ]
        vecs = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        sr._state = {"meta": meta, "vecs": vecs, "manifest": {"embed_model": sr.EMBED_MODEL}}
        sr._lexical = {}
        route.router_fallback_routings = 0
        route._reset_groq_client()

    def tearDown(self):
        sr.EMBED_CACHE_SIZE = self._orig_embed_size
        sr.clear_embedding_cache(reset_stats=True)
        sr._state = {}
        sr._lexical = {}
        route._reset_groq_client()
        super().tearDown()

    class _EmbedResp:
        def __init__(self, n):
            self.embeddings = [type("E", (), {"values": [1.0, 0.0, 0.0]})() for _ in range(n)]

    def _fake_embed(self, model, contents, config):
        return self._EmbedResp(len(contents))

    def test_ask_docs_logs_all_stages_without_user_content_or_keys(self):
        captured = {}
        prompt_sentinel = "Explain Zener diode SENTINEL_PROMPT_VALUE."
        key_sentinel = "SECRET_API_KEY_VALUE"

        def fake_generate(model, contents, config):
            captured["config"] = config
            return FakeResponse(
                "A Zener diode operates in reverse breakdown (Unit1_Semiconductor.pdf, p. 46)."
            )

        out = io.StringIO()
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": key_sentinel}, clear=False), \
             mock.patch.object(route, "Groq", None), \
             mock.patch.object(sr.client.models, "embed_content", side_effect=self._fake_embed), \
             mock.patch.object(gen.client.models, "generate_content", side_effect=fake_generate), \
             contextlib.redirect_stdout(out):
            with appmod.app.test_client() as client:
                resp = client.post("/ask-docs", json={
                    "prompt": prompt_sentinel,
                    "model": "gemini-4-hydrogen",
                    "thinking_level": "HIGH",
                })
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn("Unit1_Semiconductor.pdf p.46", data["sources"])
        self.assertTrue(data["plan"]["routed"])
        self.assertEqual(route.router_fallback_routings, 0)
        self.assertEqual(captured["config"].thinking_config.thinking_level, "HIGH")

        output = out.getvalue()
        lines = _latency_lines(output)
        stages = {_field(line, "stage") for line in lines}
        expected = {
            "validation",
            "query_planning",
            "source_resolution",
            "embedding_cache",
            "embedding_api",
            "dense_vector_search",
            "lexical_retrieval",
            "hybrid_fusion_filtering",
            "prompt_construction",
            "fallback_attempt",
            "generation",
            "total_duration",
        }
        self.assertTrue(expected.issubset(stages), expected - stages)
        request_id = data["request_id"]
        for line in lines:
            self.assertIsNotNone(_field(line, "request_id"))
            self.assertIsNotNone(_field(line, "endpoint"))
            self.assertIsNotNone(_field(line, "duration_ms"))
            self.assertIsNotNone(_field(line, "success"))
        ask_docs_lines = [l for l in lines if _field(l, "endpoint") == "/ask-docs"]
        self.assertTrue(ask_docs_lines)
        for line in ask_docs_lines:
            self.assertEqual(_field(line, "request_id"), request_id)
        self.assertNotIn(prompt_sentinel, output)
        self.assertNotIn("SENTINEL_PROMPT_VALUE", output)
        self.assertNotIn(key_sentinel, output)

    def test_upload_workflow_logs_upload_stage_and_keeps_citations(self):
        attachment_b64 = base64.b64encode(b"SECRET_ATTACHMENT_BYTES").decode("ascii")
        upload_calls = []

        def fake_generate(model, contents, config):
            if getattr(config, "response_mime_type", None) == "application/json":
                upload_calls.append(config)
                return FakeResponse(json.dumps({
                    "question": "What is a Zener diode?",
                    "retrieval_queries": ["Zener diode"],
                }))
            return FakeResponse(
                "A Zener diode operates in reverse breakdown (Unit1_Semiconductor.pdf, p. 46)."
            )

        out = io.StringIO()
        with mock.patch.object(sr.client.models, "embed_content", side_effect=self._fake_embed), \
             mock.patch.object(gen.client.models, "generate_content", side_effect=fake_generate), \
             contextlib.redirect_stdout(out):
            with appmod.app.test_client() as client:
                resp = client.post("/ask-docs", json={
                    "prompt": "Solve the attached question",
                    "model": "gemini-4-hydrogen",
                    "files": [{"fileData": attachment_b64, "fileMime": "image/png"}],
                })
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn("Unit1_Semiconductor.pdf p.46", data["sources"])
        self.assertNotIn("could not read", data["response"].lower())
        self.assertEqual(len(upload_calls), 1)
        stages = {_field(line, "stage") for line in _latency_lines(out.getvalue())}
        self.assertIn("upload_interpretation", stages)
        self.assertIn("total_duration", stages)
        self.assertNotIn(attachment_b64, out.getvalue())
        self.assertNotIn("SECRET_ATTACHMENT_BYTES", out.getvalue())

    def test_generation_failure_logs_success_false(self):
        def failing_generate(model, contents, config):
            raise FakeApiError(503, "unavailable")

        out = io.StringIO()
        with mock.patch.object(sr.client.models, "embed_content", side_effect=self._fake_embed), \
             mock.patch.object(gen.client.models, "generate_content", side_effect=failing_generate), \
             contextlib.redirect_stdout(out):
            with appmod.app.test_client() as client:
                resp = client.post("/ask-docs", json={
                    "prompt": "Explain Zener diode.",
                    "model": "gemini-4-hydrogen",
                })
        self.assertGreaterEqual(resp.status_code, 500)
        lines = _latency_lines(out.getvalue())
        attempts = [l for l in lines if _field(l, "stage") == "fallback_attempt"]
        self.assertTrue(attempts)
        self.assertTrue(all(_field(l, "success") == "false" for l in attempts))
        gen_lines = [l for l in lines if _field(l, "stage") == "generation"]
        self.assertTrue(gen_lines)
        self.assertTrue(all(_field(l, "success") == "false" for l in gen_lines))
        total = [l for l in lines if _field(l, "stage") == "total_duration"]
        self.assertTrue(total)
        self.assertEqual(_field(total[-1], "success"), "false")

    def test_plain_ask_endpoint_logs_validation_generation_and_total(self):
        captured = {}

        def fake_generate(model, contents, config):
            captured["model"] = model
            captured["config"] = config
            return FakeResponse("plain answer")

        out = io.StringIO()
        with mock.patch.object(appmod.client.models, "generate_content", side_effect=fake_generate), \
             contextlib.redirect_stdout(out):
            with appmod.app.test_client() as client:
                resp = client.post("/ask", json={
                    "prompt": "Explain the photoelectric effect",
                    "model": "gemini-4-hydrogen",
                    "thinking_level": "HIGH",
                })
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(captured["model"], "gemini-4-hydrogen")
        self.assertEqual(captured["config"].thinking_config.thinking_level, "HIGH")
        lines = _latency_lines(out.getvalue())
        stages = {_field(l, "stage") for l in lines}
        self.assertTrue({"validation", "generation", "total_duration"}.issubset(stages))
        self.assertTrue(all(_field(l, "endpoint") == "/ask" for l in lines))
        self.assertEqual(_field(lines[0], "request_id"), resp.get_json()["request_id"])
        self.assertNotIn("Explain the photoelectric effect", out.getvalue())


if __name__ == "__main__":
    unittest.main()
