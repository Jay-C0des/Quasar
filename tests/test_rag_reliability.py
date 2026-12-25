"""Offline regression tests for Quasar's RAG reliability overhaul.

These tests use synthetic in-memory indexes and mocked SDK calls; they never
consume real Gemini/Groq quota.

Run with::

    python -m unittest tests.test_rag_reliability -v
"""

import os
import sys
import unittest
from unittest import mock

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import step4_retrieve as sr
import step3_route
import step5_generate
from google.genai import types


def _synthetic_state():
    meta = [
        {"text": "particle in a box energy levels are quantised En proportional to n squared", "source": "Unit3.pdf", "page": 1},
        {"text": "particle in a one dimensional rigid box wavefunction has nodes", "source": "Unit3.pdf", "page": 2},
        {"text": "laser stimulated emission population inversion optical cavity", "source": "Unit2.pdf", "page": 1},
        {"text": "quantum computing qubit bloch sphere superposition", "source": "Unit4.pdf", "page": 1},
    ]
    vecs = np.array([
        [1.0, 0.0, 0.0],
        [0.9, 0.1, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    sr._state = {"meta": meta, "vecs": vecs, "manifest": {"embed_model": sr.EMBED_MODEL}}
    sr._lexical = {}


class TestRetrievalPrecision(unittest.TestCase):
    def tearDown(self):
        sr._state = {}
        sr._lexical = {}

    def test_unrelated_documents_are_gated_out(self):
        _synthetic_state()
        query_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)

        def fake_embed(texts):
            return [query_vec for _ in texts]

        with mock.patch.object(sr, "embed_queries", side_effect=fake_embed):
            results = sr.retrieve("particle in a one dimensional rigid box energy", k=6)
        self.assertTrue(results, "expected some results")
        sources = {r["source"] for r in results}
        self.assertEqual(sources, {"Unit3.pdf"}, f"unrelated docs leaked: {sources}")

    def test_recall_preserved_when_nothing_matches(self):
        _synthetic_state()
        # Query orthogonal to every document: gate must not empty the results.
        query_vec = np.array([0.0, 0.0, 0.0], dtype=np.float32) + 1e-6

        def fake_embed(texts):
            return [query_vec for _ in texts]

        with mock.patch.object(sr, "embed_queries", side_effect=fake_embed):
            results = sr.retrieve("completely unrelated zebra", k=6)
        self.assertTrue(results, "gate must fall back to non-empty results")

    def test_source_filter_still_respected(self):
        _synthetic_state()
        query_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)

        def fake_embed(texts):
            return [query_vec for _ in texts]

        with mock.patch.object(sr, "embed_queries", side_effect=fake_embed):
            results = sr.retrieve("qubit", source="Unit4.pdf", strict_source=True)
        self.assertTrue(results)
        self.assertEqual({r["source"] for r in results}, {"Unit4.pdf"})


class TestContextIsolation(unittest.TestCase):
    def test_new_short_topic_does_not_inherit_history(self):
        plan = step3_route.fallback_plan(
            "auto", "lasers", history=[{"role": "user", "text": "explain the bloch sphere"}]
        )
        # No follow-up cue -> previous turn must not be folded into the query.
        self.assertIsNone(plan["retrieval_queries"])

    def test_followup_still_inherits_history(self):
        plan = step3_route.fallback_plan(
            "auto", "make it harder", history=[{"role": "user", "text": "explain the bloch sphere"}]
        )
        self.assertTrue(plan["retrieval_queries"])

    def test_prompt_labels_history_as_context_only(self):
        hits = [{"source": "Unit5.pdf", "page": 3, "text": "zero resistance"}]
        prompt = step5_generate.build_prompt(
            "lasers", hits, history=[{"role": "user", "text": "bloch sphere"},
                                     {"role": "assistant", "text": "old answer"}]
        )
        self.assertIn("PREVIOUS CONVERSATION", prompt)
        self.assertIn("context only", prompt)


class TestFormulaReliability(unittest.TestCase):
    def test_prompt_requires_formula_verification(self):
        hits = [{"source": "Unit3.pdf", "page": 1, "text": "En = n^2 h^2 / (8 m L^2)"}]
        prompt = step5_generate.build_prompt("verify E_n = n h^2 / (8 m L^2)", hits)
        self.assertIn("FORMULA CONSISTENCY", prompt)
        self.assertIn("contradicts", prompt)


def _json_response(text):
    return type("R", (), {"text": text})()


class TestAttachmentProcessing(unittest.TestCase):
    def test_image_passed_with_low_thinking_and_long_timeout(self):
        captured = {}

        def fake_generate(model, contents, config):
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            return _json_response('{"question": "solve this", "retrieval_queries": ["q"]}')

        files = [{"fileData": "aGVsbG8=", "fileMime": "image/png"}]
        with mock.patch.object(step5_generate.client.models, "generate_content", side_effect=fake_generate):
            out = step5_generate.interpret_uploads(
                "solve", files, "gemini-4-hydrogen", thinking_level="HIGH"
            )
        # The returned dict now has original_request, effective_question, and retrieval_queries
        self.assertIn("original_request", out)
        self.assertIn("effective_question", out)
        self.assertIn("retrieval_queries", out)
        self.assertEqual(out["effective_question"], "solve this")
        # Image part actually attached (text prompt part + image part + trailing prompt).
        self.assertGreaterEqual(len(captured["contents"][0].parts), 2)
        # Understanding stage forced to LOW thinking regardless of the answer level.
        self.assertEqual(captured["config"].thinking_config.thinking_level, "LOW")
        # Generous wall-clock budget for attachments.
        self.assertEqual(captured["config"].http_options.timeout, 120000)

    def test_timeout_returns_actionable_read_error(self):
        with mock.patch.object(
            step5_generate.client.models, "generate_content",
            side_effect=TimeoutError("timed out"),
        ):
            out = step5_generate.interpret_uploads(
                "solve", [{"fileData": "aGVsbG8=", "fileMime": "image/png"}],
                "gemini-4-hydrogen",
            )
        # Use effective_question instead of question
        self.assertEqual(out["effective_question"], "solve")
        self.assertEqual(out["retrieval_queries"], None)
        self.assertEqual(out["image_error"], "read")


class TestSubjectFiltering(unittest.TestCase):
    """PN junction / Zener query must not pull in laser/fibre material."""

    def tearDown(self):
        sr._state = {}
        sr._lexical = {}

    def test_laser_pages_excluded_for_diode_question(self):
        meta = [
            {"text": "A pn junction diode forms a depletion region; forward bias reduces the barrier.", "source": "Unit1_Semiconductor.pdf", "page": 45},
            {"text": "Zener diodes operate in reverse breakdown at a sharp zener voltage.", "source": "Unit1_Semiconductor.pdf", "page": 46},
            {"text": "The pn junction under reverse bias has a wide depletion region and avalanche breakdown.", "source": "Unit1_Semiconductor.pdf", "page": 47},
            {"text": "The laser diode is a p-n junction that emits light by stimulated emission in an optical cavity.", "source": "Unit2_Laser_Fibre Optics.pdf", "page": 21},
            {"text": "Population inversion in the gain medium produces coherent laser light in the resonator.", "source": "Unit2_Laser_Fibre Optics.pdf", "page": 23},
        ]
        # Unit 2 chunks are deliberately close to the query vector so the doc
        # gate keeps them; the subject filter must still remove them.
        vecs = np.array([
            [1.00, 0.00, 0.0],
            [0.98, 0.02, 0.0],
            [0.97, 0.03, 0.0],
            [0.9995, 0.01, 0.0],
            [0.9990, 0.02, 0.0],
        ], dtype=np.float32)
        vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
        sr._state = {"meta": meta, "vecs": vecs, "manifest": {"embed_model": sr.EMBED_MODEL}}
        sr._lexical = {}

        query_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)

        def fake_embed(texts):
            return [query_vec for _ in texts]

        with mock.patch.object(sr, "embed_queries", side_effect=fake_embed):
            results = sr.retrieve(
                "Compare PN junction and Zener diode in a table with 3 columns.", k=6
            )
        sources = {r["source"] for r in results}
        self.assertEqual(sources, {"Unit1_Semiconductor.pdf"}, f"laser pages leaked: {sources}")
        self.assertTrue(all(45 <= r["page"] <= 47 for r in results), results)


if __name__ == "__main__":
    unittest.main()