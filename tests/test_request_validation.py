"""Regression tests for request validation on /ask and /ask-docs."""

import os
import sys
import unittest
from unittest import mock

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import app as appmod


class FakeResponse:
    def __init__(self, text):
        self.text = text


def _plan():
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


class _PromptValidationMixin:
    ROUTE = None

    def setUp(self):
        appmod._request_log.clear()
        appmod._operation_counters.clear()
        self.addCleanup(appmod._request_log.clear)
        self.addCleanup(appmod._operation_counters.clear)

    def _post_json(self, payload):
        with appmod.app.test_client() as client:
            return client.post(self.ROUTE, json=payload)

    def _post_raw(self, raw, content_type="application/json"):
        with appmod.app.test_client() as client:
            return client.post(self.ROUTE, data=raw, content_type=content_type)

    def _assert_rejected(self, resp, expected_message=None):
        self.assertEqual(resp.status_code, 400)
        data = resp.get_json()
        self.assertIsInstance(data, dict)
        self.assertIsNotNone(data.get("request_id"))
        self.assertTrue(data.get("error"))
        if expected_message is not None:
            self.assertIn(expected_message, data["error"])

    def test_missing_prompt_returns_400(self):
        self._assert_rejected(self._post_json({}), "Prompt cannot be empty")

    def test_empty_prompt_returns_400(self):
        self._assert_rejected(
            self._post_json({"prompt": ""}), "Prompt cannot be empty"
        )

    def test_whitespace_prompt_returns_400(self):
        self._assert_rejected(
            self._post_json({"prompt": "   "}), "Prompt cannot be empty"
        )

    def test_null_prompt_returns_400(self):
        self._assert_rejected(
            self._post_json({"prompt": None}), "Prompt must be a string"
        )

    def test_integer_prompt_returns_400(self):
        for value in (7, 0):
            with self.subTest(value=value):
                self._assert_rejected(
                    self._post_json({"prompt": value}), "Prompt must be a string"
                )

    def test_list_prompt_returns_400(self):
        self._assert_rejected(
            self._post_json({"prompt": ["hello"]}), "Prompt must be a string"
        )

    def test_dictionary_prompt_returns_400(self):
        self._assert_rejected(
            self._post_json({"prompt": {"text": "hello"}}),
            "Prompt must be a string",
        )

    def test_overlong_string_prompt_returns_400(self):
        resp = self._post_json({"prompt": "x" * 10001})
        self._assert_rejected(resp, "Prompt too long")

    def test_malformed_json_returns_400(self):
        resp = self._post_raw("{not valid json")
        self._assert_rejected(resp, "body must be a JSON object")

    def test_non_object_json_returns_400(self):
        for body in ("[1, 2]", '"text"', "123", "null"):
            with self.subTest(body=body):
                resp = self._post_raw(body)
                self._assert_rejected(resp, "body must be a JSON object")

    def test_unexpected_error_is_safe_and_has_request_id(self):
        with mock.patch.object(
            appmod,
            "_validate_files",
            side_effect=RuntimeError("secret C:\\internal\\path"),
        ), mock.patch.object(appmod.traceback, "print_exc"):
            resp = self._post_json({"prompt": "hello"})
        self.assertEqual(resp.status_code, 500)
        data = resp.get_json()
        self.assertIsInstance(data, dict)
        self.assertIsNotNone(data.get("request_id"))
        self.assertNotIn("secret", data.get("error", ""))
        self.assertNotIn("internal", data.get("error", ""))
        self.assertNotIn("Traceback", data.get("error", ""))


class AskValidationTests(_PromptValidationMixin, unittest.TestCase):
    ROUTE = "/ask"

    def test_valid_string_prompt_returns_200(self):
        with mock.patch.object(
            appmod.client.models,
            "generate_content",
            return_value=FakeResponse("ok"),
        ) as generate:
            resp = self._post_json({"prompt": "  valid question  "})
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["response"], "ok")
        self.assertEqual(data["model"], appmod.DEFAULT_MODEL)
        self.assertIsNotNone(data.get("request_id"))
        generate.assert_called_once()

    def test_invalid_model_types_return_400_without_generating(self):
        for model in (None, 123, ["gemini-4-hydrogen"], {"id": "gemini-4-hydrogen"}):
            with self.subTest(model=model):
                with mock.patch.object(
                    appmod.client.models, "generate_content"
                ) as generate:
                    resp = self._post_json(
                        {"prompt": "hello", "model": model}
                    )
                self._assert_rejected(resp, "Invalid model selected")
                generate.assert_not_called()

    def test_non_list_files_returns_400(self):
        for files in (None, 123, 0, "", False, {"fileData": "aGVsbG8="}):
            with self.subTest(files=files):
                resp = self._post_json({"prompt": "hello", "files": files})
                self._assert_rejected(resp, "must be a JSON array")

    def test_non_string_file_fields_return_400(self):
        resources = [
            {"fileData": 123, "fileMime": "text/plain"},
            {"fileData": "aGVsbG8=", "fileMime": 123},
        ]
        for files in resources:
            with self.subTest(files=files):
                resp = self._post_json({"prompt": "hello", "files": [files]})
                self._assert_rejected(resp, "must be a string")

    def test_malformed_history_is_ignored_without_error(self):
        with mock.patch.object(
            appmod.client.models,
            "generate_content",
            return_value=FakeResponse("ok"),
        ):
            resp = self._post_json(
                {"prompt": "hello", "history": {"not": "a list"}}
            )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["response"], "ok")


class AskDocsValidationTests(_PromptValidationMixin, unittest.TestCase):
    ROUTE = "/ask-docs"

    def _success_patches(self):
        return (
            mock.patch.object(appmod, "plan_request", return_value=_plan()),
            mock.patch.object(
                appmod, "answer_routed", return_value=("docs answer", [])
            ),
        )

    def test_valid_string_prompt_returns_200(self):
        plan_patch, answer_patch = self._success_patches()
        with plan_patch as plan, answer_patch as answer:
            resp = self._post_json({"prompt": "  valid question  "})
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["response"], "docs answer")
        self.assertEqual(data["model"], appmod.DEFAULT_MODEL)
        self.assertIsNotNone(data.get("request_id"))
        plan.assert_called_once()
        answer.assert_called_once()

    def test_invalid_model_types_return_400_without_planning(self):
        for model in (None, 123, ["gemini-4-hydrogen"], {"id": "gemini-4-hydrogen"}):
            with self.subTest(model=model):
                with mock.patch.object(appmod, "plan_request") as plan:
                    resp = self._post_json({"prompt": "hello", "model": model})
                self._assert_rejected(resp, "Please select a valid AI model")
                plan.assert_not_called()

    def test_malformed_style_and_custom_return_400(self):
        for payload, message in (
            ({"prompt": "hello", "style": {"name": "custom"}}, "style must be a string"),
            ({"prompt": "hello", "custom": ["x"]}, "custom must be a string"),
        ):
            with self.subTest(payload=payload):
                self._assert_rejected(self._post_json(payload), message)

    def test_non_string_source_returns_400(self):
        resp = self._post_json({"prompt": "hello", "source": 123})
        self._assert_rejected(resp, "source must be a string")

    def test_non_list_files_returns_400(self):
        for files in (None, 123, 0, "", False, {"fileData": "aGVsbG8="}):
            with self.subTest(files=files):
                resp = self._post_json({"prompt": "hello", "files": files})
                self._assert_rejected(resp, "must be a JSON array")

    def test_non_string_file_fields_return_400(self):
        resources = [
            {"fileData": 123, "fileMime": "text/plain"},
            {"fileData": "aGVsbG8=", "fileMime": 123},
        ]
        for files in resources:
            with self.subTest(files=files):
                resp = self._post_json({"prompt": "hello", "files": [files]})
                self._assert_rejected(resp, "must be a string")

    def test_malformed_history_is_ignored_without_error(self):
        plan_patch, answer_patch = self._success_patches()
        with plan_patch, answer_patch:
            resp = self._post_json(
                {"prompt": "hello", "history": ["not", "a", "dict", 123]}
            )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["response"], "docs answer")


if __name__ == "__main__":
    unittest.main()
