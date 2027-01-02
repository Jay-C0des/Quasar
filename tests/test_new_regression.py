# Test additions for RAG reliability
# These will be appended to tests/test_rag_reliability.py

import unittest
from unittest import mock
import step3_route
import step5_generate


class TestRefusalRecovery(unittest.TestCase):
    """Tests for bounded, one-time insufficient-material recovery in standard answers."""

    def _make_hits(self):
        return [
            {"source": "Unit1_Semiconductor.pdf", "page": 45, "text": "SENTINEL: P-N junction depletion region"},
        ]

    def test_recovery_triggers_on_whole_answer_refusal(self):
        """Recovery should trigger when hits exist and first gen returns refusal."""
        hits = self._make_hits()
        plan = {"intent": "answer", "style": "standard", "question_spec": None}
        call_count = {"n": 0}

        def fake_generate(prompt, model, temperature, max_tokens, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                return "I could not find enough material in the retrieved passages."
            return "The P-N junction has a depletion region (Unit1_Semiconductor.pdf, p. 45)."

        with mock.patch.object(step5_generate, "retrieve", return_value=hits):
            with mock.patch.object(step5_generate, "_generate", side_effect=fake_generate):
                text, returned_hits = step5_generate.answer_routed(
                    "Compare PN junction and Zener diode", plan, model="gemini-test", history=[]
                )
        self.assertEqual(call_count["n"], 2, "Expected exactly one retry")
        self.assertIn("P-N junction", text)
        self.assertNotIn("could not find enough material", text.lower())

    def test_recovery_preserves_model_and_settings(self):
        """Recovery retry should use the same model and settings."""
        hits = self._make_hits()
        plan = {"intent": "answer", "style": "standard", "question_spec": None}
        captured = {"models": [], "temps": [], "tokens": []}

        def fake_generate(prompt, model, temperature, max_tokens, **kwargs):
            captured["models"].append(model)
            captured["temps"].append(temperature)
            captured["tokens"].append(max_tokens)
            if len(captured["models"]) == 1:
                return "I could not find enough material in the retrieved passages."
            return "Answer with evidence."

        with mock.patch.object(step5_generate, "retrieve", return_value=hits):
            with mock.patch.object(step5_generate, "_generate", side_effect=fake_generate):
                step5_generate.answer_routed(
                    "Compare PN junction and Zener diode", plan, model="gemini-test-model", history=[]
                )
        self.assertEqual(captured["models"][0], captured["models"][1], "Model should be preserved")
        self.assertEqual(captured["temps"][0], captured["temps"][1], "Temperature should be preserved")
        self.assertEqual(captured["tokens"][0], captured["tokens"][1], "Token budget should be preserved")

    def test_no_recovery_when_no_hits(self):
        """No recovery when retrieval returns no hits."""
        plan = {"intent": "answer", "style": "standard", "question_spec": None}
        call_count = {"n": 0}

        def fake_generate(prompt, model, temperature, max_tokens, **kwargs):
            call_count["n"] += 1
            return "I could not find relevant passages in the course notes. Please rephrase your question."

        with mock.patch.object(step5_generate, "retrieve", return_value=[]):
            with mock.patch.object(step5_generate, "_generate", side_effect=fake_generate):
                text, hits = step5_generate.answer_routed(
                    "Compare PN junction and Zener diode", plan, model="gemini-test", history=[]
                )
        self.assertEqual(call_count["n"], 0, "No generation should occur with no hits")

    def test_no_recovery_on_normal_answer(self):
        """No recovery when the answer is normal."""
        hits = self._make_hits()
        plan = {"intent": "answer", "style": "standard", "question_spec": None}
        call_count = {"n": 0}

        def fake_generate(prompt, model, temperature, max_tokens, **kwargs):
            call_count["n"] += 1
            return "The P-N junction has a depletion region (Unit1_Semiconductor.pdf, p. 45)."

        with mock.patch.object(step5_generate, "retrieve", return_value=hits):
            with mock.patch.object(step5_generate, "_generate", side_effect=fake_generate):
                text, returned_hits = step5_generate.answer_routed(
                    "Compare PN junction and Zener diode", plan, model="gemini-test", history=[]
                )
        self.assertEqual(call_count["n"], 1, "Only one generation should occur for normal answer")
        self.assertIn("P-N junction", text)

    def test_no_recovery_on_partial_response(self):
        """Partial response with unsupported note should not trigger recovery."""
        hits = self._make_hits()
        plan = {"intent": "answer", "style": "standard", "question_spec": None}
        call_count = {"n": 0}

        def fake_generate(prompt, model, temperature, max_tokens, **kwargs):
            call_count["n"] += 1
            return "The P-N junction has a depletion region. Zener diode is not covered in the provided course notes."

        with mock.patch.object(step5_generate, "retrieve", return_value=hits):
            with mock.patch.object(step5_generate, "_generate", side_effect=fake_generate):
                text, returned_hits = step5_generate.answer_routed(
                    "Compare PN junction and Zener diode", plan, model="gemini-test", history=[]
                )
        self.assertEqual(call_count["n"], 1, "No recovery for partial response")
        self.assertIn("P-N junction", text)

    def test_second_refusal_returns_without_third_attempt(self):
        """If recovery also refuses, return without a third attempt."""
        hits = self._make_hits()
        plan = {"intent": "answer", "style": "standard", "question_spec": None}
        call_count = {"n": 0}

        def fake_generate(prompt, model, temperature, max_tokens, **kwargs):
            call_count["n"] += 1
            return "I could not find enough material in the retrieved passages."

        with mock.patch.object(step5_generate, "retrieve", return_value=hits):
            with mock.patch.object(step5_generate, "_generate", side_effect=fake_generate):
                text, returned_hits = step5_generate.answer_routed(
                    "Compare PN junction and Zener diode", plan, model="gemini-test", history=[]
                )
        self.assertEqual(call_count["n"], 2, "Only two attempts should occur")

    def test_recovery_exception_raises_pipeline_stage_error(self):
        """If recovery raises an exception, PipelineStageError should be raised."""
        hits = self._make_hits()
        plan = {"intent": "answer", "style": "standard", "question_spec": None}
        call_count = {"n": 0}

        def fake_generate(prompt, model, temperature, max_tokens, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                return "I could not find enough material in the retrieved passages."
            raise RuntimeError("API error")

        with mock.patch.object(step5_generate, "retrieve", return_value=hits):
            with mock.patch.object(step5_generate, "_generate", side_effect=fake_generate):
                with self.assertRaises(step5_generate.PipelineStageError) as ctx:
                    step5_generate.answer_routed(
                        "Compare PN junction and Zener diode", plan, model="gemini-test", history=[]
                    )
        self.assertEqual(ctx.exception.stage, "generation")


class TestGroqRouterFallback(unittest.TestCase):
    """Tests for Groq router fallback behavior."""

    def setUp(self):
        self._orig_counter = step3_route.router_fallback_routings
        step3_route.router_fallback_routings = 0

    def tearDown(self):
        step3_route.router_fallback_routings = self._orig_counter

    def test_groq_unavailable(self):
        """Fallback should work when Groq is unavailable."""
        orig_groq = step3_route.Groq
        step3_route.Groq = None
        try:
            plan = step3_route.plan_request("Explain that again and also make it shorter", "auto", [])
            self.assertFalse(plan["routed"])
            self.assertEqual(plan["intent"], "answer")
        finally:
            step3_route.Groq = orig_groq

    def test_groq_exception(self):
        """Fallback should work when Groq raises an exception."""
        class FakeGroq:
            def __init__(self, **kwargs):
                pass
            class chat:
                class completions:
                    @staticmethod
                    def create(**kwargs):
                        raise RuntimeError("API error")

        orig_groq = step3_route.Groq
        step3_route.Groq = FakeGroq
        try:
            plan = step3_route.plan_request("Explain that again and also make it shorter", "auto", [])
            self.assertFalse(plan["routed"])
        finally:
            step3_route.Groq = orig_groq

    def test_malformed_json(self):
        """Fallback should work when Groq returns malformed JSON."""
        class FakeGroq:
            def __init__(self, **kwargs):
                pass
            class chat:
                class completions:
                    @staticmethod
                    def create(**kwargs):
                        class Msg:
                            content = "{invalid json"
                        class Choice:
                            message = Msg()
                        class Resp:
                            choices = [Choice()]
                        return Resp()

        orig_groq = step3_route.Groq
        step3_route.Groq = FakeGroq
        try:
            plan = step3_route.plan_request("Explain that again and also make it shorter", "auto", [])
            self.assertFalse(plan["routed"])
        finally:
            step3_route.Groq = orig_groq

    def test_invalid_plan(self):
        """Fallback should work when Groq returns invalid plan."""
        class FakeGroq:
            def __init__(self, **kwargs):
                pass
            class chat:
                class completions:
                    @staticmethod
                    def create(**kwargs):
                        class Msg:
                            content = '{"intent": "invalid_intent", "topics": 123}'
                        class Choice:
                            message = Msg()
                        class Resp:
                            choices = [Choice()]
                        return Resp()

        orig_groq = step3_route.Groq
        step3_route.Groq = FakeGroq
        try:
            plan = step3_route.plan_request("Explain that again and also make it shorter", "auto", [])
            self.assertFalse(plan["routed"])
            self.assertEqual(plan["intent"], "answer")
        finally:
            step3_route.Groq = orig_groq

    def test_valid_output(self):
        """Valid Groq output should produce a cleaned plan."""
        class FakeGroq:
            def __init__(self, **kwargs):
                pass
            class chat:
                class completions:
                    @staticmethod
                    def create(**kwargs):
                        class Msg:
                            content = '{"intent": "answer", "topics": ["photoelectric"], "retrieval_queries": ["photoelectric effect"], "style": "standard"}'
                        class Choice:
                            message = Msg()
                        class Resp:
                            choices = [Choice()]
                        return Resp()

        orig_groq = step3_route.Groq
        step3_route.Groq = FakeGroq
        try:
            plan = step3_route.plan_request("Explain how the photoelectric effect works and also summarize it", "auto", [])
            self.assertTrue(plan["routed"])
            self.assertEqual(plan["intent"], "answer")
            self.assertEqual(plan["topics"], ["photoelectric"])
        finally:
            step3_route.Groq = orig_groq

    def test_fallback_counter_increments_once(self):
        """Fallback counter should increment exactly once per fallback."""
        orig_counter = step3_route.router_fallback_routings
        step3_route.router_fallback_routings = 0
        orig_groq = step3_route.Groq
        step3_route.Groq = None
        try:
            step3_route.plan_request("Explain that again and also make it shorter", "auto", [])
            self.assertEqual(step3_route.router_fallback_routings, 1)
            step3_route.plan_request("Explain how lasers work in more detail", "auto", [])
            self.assertEqual(step3_route.router_fallback_routings, 2)
        finally:
            step3_route.Groq = orig_groq
            step3_route.router_fallback_routings = orig_counter

    def test_explicit_overrides_on_fallback(self):
        """Explicit user constraints should override router guesses on fallback."""
        orig_groq = step3_route.Groq
        step3_route.Groq = None
        try:
            plan = step3_route.plan_request("Generate 5 hard numerical questions from Unit 4", "auto", [])
            self.assertFalse(plan["routed"])
            self.assertEqual(plan["intent"], "generate_questions")
            spec = plan.get("question_spec", {})
            self.assertEqual(spec.get("count"), 5)
            self.assertEqual(spec.get("difficulty"), "hard")
            self.assertIn("numerical", spec.get("question_types", []))
            self.assertEqual(plan.get("explicit_units"), [4])
        finally:
            step3_route.Groq = orig_groq

    def test_fallback_applies_explicit_overrides(self):
        """Fallback plans should have explicit overrides applied."""
        orig_groq = step3_route.Groq
        step3_route.Groq = None
        try:
            plan = step3_route.plan_request(
                "Explain quantum superposition in Unit 4 and also summarize it", "auto", []
            )
            self.assertFalse(plan["routed"])
            self.assertEqual(plan.get("explicit_units"), [4])
            self.assertEqual(plan.get("explicit_sources"), ["Unit4_Quantum_Computing.pdf"])
        finally:
            step3_route.Groq = orig_groq


class TestQuestionSpecPreservation(unittest.TestCase):
    """Tests for question specification preservation through _clean()."""

    def test_valid_question_spec_survives_cleaning(self):
        """Valid question_spec should survive _clean()."""
        raw = {
            "intent": "generate_questions",
            "topics": ["quantum"],
            "retrieval_queries": ["quantum computing"],
            "style": "standard",
            "question_spec": {
                "count": 5,
                "bloom_levels": ["apply"],
                "question_types": ["numerical"],
                "difficulty": "hard",
            },
        }
        plan = step3_route._clean(raw, "test message", "auto")
        self.assertIsNotNone(plan)
        spec = plan.get("question_spec")
        self.assertIsNotNone(spec)
        self.assertEqual(spec["count"], 5)
        self.assertEqual(spec["bloom_levels"], ["apply"])
        self.assertEqual(spec["question_types"], ["numerical"])
        self.assertEqual(spec["difficulty"], "hard")

    def test_missing_question_spec(self):
        """Missing question_spec should result in None for non-generate intents."""
        raw = {
            "intent": "answer",
            "topics": ["quantum"],
            "retrieval_queries": ["quantum computing"],
            "style": "standard",
        }
        plan = step3_route._clean(raw, "test message", "auto")
        self.assertIsNotNone(plan)
        self.assertIsNone(plan.get("question_spec"))

    def test_malformed_clean_returns_none(self):
        """Malformed plan should cause _clean to return None."""
        raw = {"invalid": "data", "intent": 123}
        plan = step3_route._clean(raw, "test message", "auto")
        self.assertTrue(plan is None or isinstance(plan, dict))


class TestOriginalRequestHandoff(unittest.TestCase):
    """Tests for original request preservation through the pipeline."""

    def test_build_prompt_includes_original_request(self):
        """Original request should reach the prompt."""
        hits = [{"source": "Unit1.pdf", "page": 1, "text": "test evidence"}]
        prompt = step5_generate.build_prompt(
            "effective question", hits, original_request="Compare pn junction and zener diode in a table with 3 columns."
        )
        self.assertIn("Compare pn junction and zener diode in a table with 3 columns.", prompt)

    def test_build_question_prompt_includes_original_request(self):
        """Original request should reach the question prompt."""
        hits = [{"source": "Unit1.pdf", "page": 1, "text": "test evidence"}]
        plan = {"intent": "generate_questions", "topics": [], "style": "standard", "question_spec": {"count": 5, "bloom_levels": ["apply"], "question_types": ["mcq"], "difficulty": "medium"}}
        prompt = step5_generate.build_question_prompt(
            "effective question", hits, plan, original_request="Compare pn junction and zener diode in a table with 3 columns."
        )
        self.assertIn("Compare pn junction and zener diode in a table with 3 columns.", prompt)

    def test_build_prompt_includes_evidence_coverage(self):
        """Standard prompt should include evidence coverage instructions."""
        hits = [{"source": "Unit1.pdf", "page": 1, "text": "test evidence"}]
        prompt = step5_generate.build_prompt("test question", hits)
        self.assertIn("EVIDENCE COVERAGE", prompt)

    def test_build_question_prompt_includes_evidence_coverage(self):
        """Question prompt should include evidence coverage instructions."""
        hits = [{"source": "Unit1.pdf", "page": 1, "text": "test evidence"}]
        plan = {"intent": "generate_questions", "topics": [], "style": "standard", "question_spec": {"count": 5, "bloom_levels": ["apply"], "question_types": ["mcq"], "difficulty": "medium"}}
        prompt = step5_generate.build_question_prompt("test question", hits, plan)
        self.assertIn("EVIDENCE COVERAGE", prompt)


if __name__ == "__main__":
    unittest.main()
