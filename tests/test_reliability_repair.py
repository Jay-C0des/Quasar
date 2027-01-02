"""Regression tests for the reliability repair pass.

Covers:
* rate-log trimming persistence for text, image and PDF counters
* the two-value ``_validate_files`` contract and its HTTP callers
* AI gateway fallback eligibility and resource requirements
* deterministic concurrent recovery-probe reservation
"""

import base64
import os
import sys
import threading
import unittest
from unittest import mock

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import app as appmod
import ai_gateway as gw
import model_registry as reg


class FakeApiError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class RateLogPersistenceTests(unittest.TestCase):
    def setUp(self):
        self._old_max = appmod._RATE_LOG_MAX_ENTRIES
        appmod._RATE_LOG_MAX_ENTRIES = 5
        appmod._request_log.clear()
        appmod._operation_counters.clear()

    def tearDown(self):
        appmod._RATE_LOG_MAX_ENTRIES = self._old_max
        appmod._request_log.clear()
        appmod._operation_counters.clear()

    def test_text_log_is_trimmed_and_keeps_newest(self):
        ip = "10.0.0.1"
        for ts in range(1, 11):
            appmod._record_rate_limit(ip, float(ts), "text")
        self.assertEqual(
            appmod._request_log[ip],
            [6.0, 7.0, 8.0, 9.0, 10.0],
        )

    def test_image_log_is_trimmed_and_keeps_newest(self):
        ip = "10.0.0.2"
        for ts in range(1, 11):
            appmod._record_rate_limit(ip, float(ts), "image")
        self.assertEqual(
            appmod._operation_counters[ip]["image"],
            [6.0, 7.0, 8.0, 9.0, 10.0],
        )

    def test_pdf_log_is_trimmed_and_keeps_newest(self):
        ip = "10.0.0.3"
        for ts in range(1, 11):
            appmod._record_rate_limit(ip, float(ts), "pdf")
        self.assertEqual(
            appmod._operation_counters[ip]["pdf"],
            [6.0, 7.0, 8.0, 9.0, 10.0],
        )

    def test_operation_counters_are_independent(self):
        ip = "10.0.0.4"
        for ts in range(1, 8):
            appmod._record_rate_limit(ip, float(ts), "image")
        for ts in range(101, 108):
            appmod._record_rate_limit(ip, float(ts), "pdf")
        for ts in range(201, 208):
            appmod._record_rate_limit(ip, float(ts), "text")

        self.assertEqual(appmod._operation_counters[ip]["image"], [3.0, 4.0, 5.0, 6.0, 7.0])
        self.assertEqual(appmod._operation_counters[ip]["pdf"], [103.0, 104.0, 105.0, 106.0, 107.0])
        self.assertEqual(appmod._request_log[ip], [203.0, 204.0, 205.0, 206.0, 207.0])

    def test_rate_limit_window_and_retry_after_behaviour_unchanged(self):
        ip = "10.0.0.5"
        now = 5000.0
        with mock.patch.object(appmod, "RATE_LIMIT", 2), \
             mock.patch.object(appmod, "RATE_WINDOW", 60), \
             mock.patch.object(appmod.time, "time", return_value=now):
            appmod._record_rate_limit(ip, now - 20, "text")
            appmod._record_rate_limit(ip, now - 10, "text")

            limited, retry_after = appmod.is_rate_limited(ip, "text")
            self.assertTrue(limited)
            # Oldest timestamp exits the 60s window 40s from now.
            self.assertEqual(retry_after, 40)

        with mock.patch.object(appmod, "RATE_LIMIT", 2), \
             mock.patch.object(appmod, "RATE_WINDOW", 60), \
             mock.patch.object(appmod.time, "time", return_value=now + 55):
            limited, retry_after = appmod.is_rate_limited(ip, "text")
            self.assertFalse(limited)
            self.assertEqual(retry_after, 0)

    def test_operation_specific_rate_limit_uses_window(self):
        ip = "10.0.0.6"
        now = 5000.0
        with mock.patch.object(appmod, "IMAGE_RATE_LIMIT", 2), \
             mock.patch.object(appmod, "RATE_WINDOW", 60), \
             mock.patch.object(appmod.time, "time", return_value=now):
            appmod._record_rate_limit(ip, now - 5, "image")
            appmod._record_rate_limit(ip, now - 15, "image")
            limited, retry_after = appmod.is_rate_limited(ip, "image")
            self.assertTrue(limited)
            self.assertEqual(retry_after, 45)


class ValidateFilesContractTests(unittest.TestCase):
    REQUEST_ID = "test-request-id"

    def _validate(self, files):
        with appmod.app.test_request_context("/ask"):
            appmod.g.request_id = self.REQUEST_ID
            result = appmod._validate_files(files)
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2, result)
        return result

    def _valid_file(self, payload=b"hello", mime="text/plain"):
        return {
            "fileData": base64.b64encode(payload).decode("ascii"),
            "fileMime": mime,
        }

    def test_empty_files_is_success(self):
        valid, error = self._validate([])
        self.assertEqual(valid, [])
        self.assertIsNone(error)

    def test_valid_file_is_returned_unchanged(self):
        f = self._valid_file()
        valid, error = self._validate([f])
        self.assertIsNone(error)
        self.assertEqual(valid, [f])

    def _assert_failure(self, files, expected_message):
        valid, error = self._validate(files)
        self.assertEqual(valid, [])
        self.assertIsInstance(error, dict)
        self.assertIn(expected_message, error["error"])
        self.assertEqual(error["request_id"], self.REQUEST_ID)

    def test_rejects_non_list_files_field(self):
        self._assert_failure("not-a-list", "must be a JSON array")

    def test_rejects_too_many_files(self):
        files = [self._valid_file() for _ in range(6)]
        self._assert_failure(files, "Too many files")

    def test_rejects_non_object_file_entry(self):
        self._assert_failure(["not-an-object"], "invalid structure")

    def test_rejects_missing_file_data(self):
        self._assert_failure([{"fileMime": "text/plain"}], "missing 'fileData'")

    def test_rejects_missing_file_mime(self):
        self._assert_failure([{"fileData": "aGVsbG8="}], "missing 'fileMime'")

    def test_rejects_invalid_base64(self):
        self._assert_failure(
            [{"fileData": "not valid base64!!!", "fileMime": "text/plain"}],
            "invalid base64",
        )

    def test_rejects_oversized_single_file(self):
        oversized = b"x" * (8 * 1024 * 1024 + 1)
        with mock.patch.object(appmod, "_validate_base64", return_value=(True, oversized)):
            self._assert_failure([self._valid_file()], "too large")

    def test_rejects_total_size_over_limit(self):
        chunk = b"x" * (7 * 1024 * 1024)
        with mock.patch.object(appmod, "_validate_base64", return_value=(True, chunk)):
            self._assert_failure(
                [self._valid_file() for _ in range(3)],
                "Total decoded upload size exceeds limit",
            )

    def test_all_failure_paths_return_two_values(self):
        scenarios = [
            "not-a-list",
            [self._valid_file() for _ in range(6)],
            ["not-an-object"],
            [{"fileMime": "text/plain"}],
            [{"fileData": "aGVsbG8="}],
            [{"fileData": "!!!", "fileMime": "text/plain"}],
        ]
        for files in scenarios:
            with self.subTest(files=files):
                valid, error = self._validate(files)
                self.assertEqual(valid, [])
                self.assertIsInstance(error, dict)

    def test_ask_route_returns_400_for_invalid_files(self):
        appmod._request_log.clear()
        appmod._operation_counters.clear()
        with appmod.app.test_client() as client:
            resp = client.post("/ask", json={
                "prompt": "hello",
                "model": reg.default_model_id(),
                "files": [{"fileData": "!!!", "fileMime": "text/plain"}],
            })
        self.assertEqual(resp.status_code, 400)
        data = resp.get_json()
        self.assertIn("invalid base64", data["error"])
        self.assertIsNotNone(data.get("request_id"))

    def test_ask_docs_route_returns_400_for_invalid_files(self):
        appmod._request_log.clear()
        appmod._operation_counters.clear()
        with appmod.app.test_client() as client:
            resp = client.post("/ask-docs", json={
                "prompt": "hello",
                "model": reg.default_model_id(),
                "files": "not-a-list",
            })
        self.assertEqual(resp.status_code, 400)
        data = resp.get_json()
        self.assertIn("JSON array", data["error"])
        self.assertIsNotNone(data.get("request_id"))


class FallbackEligibilityTests(unittest.TestCase):
    def setUp(self):
        gw._HEALTH.clear()
        gw._PROBE_IN_FLIGHT.clear()
        gw._LAST_RECOVERY.clear()
        self._fallback_flags = {
            mid: spec.fallback_eligible for mid, spec in reg.MODELS.items()
        }
        self._tiers = {
            mid: spec.capability_tier for mid, spec in reg.MODELS.items()
        }
        self._supports = {
            mid: spec.supports_generate_content for mid, spec in reg.MODELS.items()
        }

    def tearDown(self):
        for mid, value in self._fallback_flags.items():
            reg.MODELS[mid].fallback_eligible = value
        for mid, value in self._tiers.items():
            reg.MODELS[mid].capability_tier = value
        for mid, value in self._supports.items():
            reg.MODELS[mid].supports_generate_content = value
        gw._HEALTH.clear()
        gw._PROBE_IN_FLIGHT.clear()
        gw._LAST_RECOVERY.clear()

    def test_ineligible_model_never_selected_as_automatic_fallback(self):
        reg.MODELS["gemini-4-hydrogen"].fallback_eligible = False
        chain = gw.fallback_chain(min_tier=2)
        self.assertNotIn("gemini-4-hydrogen", chain)
        self.assertIn("gemini-3.8-flash", chain)
        self.assertIn("gemini-3.6-flash", chain)

    def test_ineligible_requested_model_is_still_allowed_manually(self):
        reg.MODELS["gemini-4-hydrogen"].fallback_eligible = False
        chain = gw.fallback_chain(min_tier=2, requested_model="gemini-4-hydrogen")
        self.assertEqual(chain[0], "gemini-4-hydrogen")
        self.assertEqual(chain.count("gemini-4-hydrogen"), 1)
        for mid in chain[1:]:
            self.assertTrue(reg.MODELS[mid].fallback_eligible, mid)

    def test_ineligible_model_not_used_as_fallback_for_other_request(self):
        reg.MODELS["gemini-3.8-flash"].fallback_eligible = False
        chain = gw.fallback_chain(min_tier=2, requested_model="gemini-4-hydrogen")
        self.assertEqual(chain[0], "gemini-4-hydrogen")
        self.assertNotIn("gemini-3.8-flash", chain)

    def test_chain_returns_all_eligible_models_in_order(self):
        self.assertEqual(
            gw.fallback_chain(min_tier=2),
            ["gemini-3.8-flash", "gemini-4-hydrogen", "gemini-3.6-flash"],
        )
        self.assertEqual(
            gw.fallback_chain(min_tier=2, requested_model="gemini-3.6-flash"),
            ["gemini-3.6-flash", "gemini-3.8-flash", "gemini-4-hydrogen"],
        )

    def test_minimum_capability_tier_is_respected(self):
        chain = gw.fallback_chain(min_tier=3)
        self.assertEqual(chain, ["gemini-4-hydrogen"])
        for mid in chain:
            self.assertGreaterEqual(reg.MODELS[mid].capability_tier, 3)

    def test_image_request_excludes_text_only_models(self):
        chain = gw.fallback_chain(min_tier=1, has_images=True)
        self.assertNotIn("gemini-3.5-flash-lite", chain)
        for mid in chain:
            self.assertTrue(reg.MODELS[mid].image_input, mid)

    def test_supports_generate_content_is_respected(self):
        reg.MODELS["gemini-3.8-flash"].supports_generate_content = False
        chain = gw.fallback_chain(min_tier=2)
        self.assertNotIn("gemini-3.8-flash", chain)
        chain_requested = gw.fallback_chain(min_tier=2, requested_model="gemini-3.8-flash")
        self.assertNotIn("gemini-3.8-flash", chain_requested)

    def test_healthy_models_preferred_but_unhealthy_returned_as_fallback_candidates(self):
        for _ in range(2):
            gw.record_failure("gemini-3.8-flash", True, "rate_limit")
        chain = gw.fallback_chain(min_tier=2)
        self.assertNotIn("gemini-3.8-flash", chain)
        self.assertIn("gemini-4-hydrogen", chain)

        for model in ("gemini-4-hydrogen", "gemini-3.6-flash"):
            for _ in range(2):
                gw.record_failure(model, True, "rate_limit")
        chain = gw.fallback_chain(min_tier=2)
        self.assertEqual(
            set(chain),
            {"gemini-3.8-flash", "gemini-4-hydrogen", "gemini-3.6-flash"},
        )

    def test_chain_construction_does_not_reserve_or_record_probes(self):
        for _ in range(2):
            gw.record_failure("gemini-4-hydrogen", True, "rate_limit")
        chain = gw.fallback_chain(min_tier=2)
        self.assertEqual(chain, ["gemini-3.8-flash", "gemini-3.6-flash"])
        self.assertEqual(gw._PROBE_IN_FLIGHT, {})
        self.assertEqual(gw._LAST_RECOVERY, {})


class GatewayErrorPolicyTests(unittest.TestCase):
    def setUp(self):
        gw._HEALTH.clear()
        gw._PROBE_IN_FLIGHT.clear()
        gw._LAST_RECOVERY.clear()

    def tearDown(self):
        gw._HEALTH.clear()
        gw._PROBE_IN_FLIGHT.clear()
        gw._LAST_RECOVERY.clear()

    def test_bad_request_raises_without_fallback_or_probe_leak(self):
        model = "gemini-4-hydrogen"
        gw.record_failure(model, True, "rate_limit")
        gw.record_failure(model, True, "rate_limit")
        calls = []

        def call(m):
            calls.append(m)
            raise FakeApiError(400, "invalid request")

        with self.assertRaises(gw.SanitizedProviderError):
            gw.generate(call, [model, "gemini-3.8-flash"], min_tier=2, max_attempts=3)
        self.assertEqual(calls, [model])
        self.assertNotIn(model, gw._PROBE_IN_FLIGHT)

    def test_transient_error_can_fall_back_to_next_model(self):
        calls = []

        def call(m):
            calls.append(m)
            if m == "gemini-3.8-flash":
                raise FakeApiError(429, "rate limit")
            return "ok"

        result, used = gw.generate(
            call, ["gemini-3.8-flash", "gemini-4-hydrogen"], min_tier=2, max_attempts=3
        )
        self.assertEqual((result, used), ("ok", "gemini-4-hydrogen"))
        self.assertEqual(calls, ["gemini-3.8-flash", "gemini-4-hydrogen"])
        self.assertEqual(gw._PROBE_IN_FLIGHT, {})


class RecoveryProbeConcurrencyTests(unittest.TestCase):
    def setUp(self):
        gw._HEALTH.clear()
        gw._PROBE_IN_FLIGHT.clear()
        gw._LAST_RECOVERY.clear()

    def tearDown(self):
        gw._HEALTH.clear()
        gw._PROBE_IN_FLIGHT.clear()
        gw._LAST_RECOVERY.clear()

    @staticmethod
    def _make_unhealthy(model):
        gw.record_failure(model, True, "rate_limit")
        gw.record_failure(model, True, "rate_limit")
        assert not gw.is_healthy(model)

    def test_probe_reservation_is_held_during_provider_call(self):
        model = "gemini-4-hydrogen"
        self._make_unhealthy(model)

        started = threading.Event()
        release = threading.Event()
        calls = []
        results = []
        errors = []

        def blocking_call(m):
            calls.append(m)
            started.set()
            if not release.wait(5):
                raise RuntimeError("test timed out waiting for release")
            return "ok"

        def worker():
            try:
                results.append(gw.generate(blocking_call, [model], min_tier=2, max_attempts=1))
            except Exception as exc:  # pragma: no cover - asserted below
                errors.append(exc)

        thread = threading.Thread(target=worker)
        thread.start()
        try:
            self.assertTrue(started.wait(5), "first probe never started")
            # Reservation remains active for the entire provider call.
            self.assertIn(model, gw._PROBE_IN_FLIGHT)

            # The global lock must not be held during the provider call.
            acquired = gw._LOCK.acquire(blocking=False)
            self.assertTrue(acquired, "global lock was held during provider call")
            if acquired:
                gw._LOCK.release()

            # A concurrent request must not launch a second probe for the model.
            second_calls = []

            def second_call(m):
                second_calls.append(m)
                return "should-not-run"

            with self.assertRaises(RuntimeError):
                gw.generate(second_call, [model], min_tier=2, max_attempts=1)
            self.assertEqual(second_calls, [])
            self.assertEqual(calls, [model])
        finally:
            release.set()
            thread.join(5)

        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(results, [("ok", model)])
        self.assertNotIn(model, gw._PROBE_IN_FLIGHT)

    def test_failed_probe_releases_reservation_and_updates_timestamp(self):
        model = "gemini-3.8-flash"
        self._make_unhealthy(model)
        calls = []

        def failing_call(m):
            calls.append(m)
            raise FakeApiError(503, "unavailable")

        with self.assertRaises(gw.SanitizedProviderError):
            gw.generate(failing_call, [model], min_tier=2, max_attempts=1)

        self.assertNotIn(model, gw._PROBE_IN_FLIGHT)
        self.assertGreater(gw._LAST_RECOVERY.get(model, 0.0), 0.0)

        # No stale reservation: a subsequent probe is allowed to run.
        def succeeding_call(m):
            calls.append(m)
            return "recovered"

        result, used = gw.generate(succeeding_call, [model], min_tier=2, max_attempts=1)
        self.assertEqual((result, used), ("recovered", model))
        self.assertEqual(calls, [model, model])
        self.assertNotIn(model, gw._PROBE_IN_FLIGHT)

    def test_probe_auth_failure_does_not_fallback_or_leak_reservation(self):
        model = "gemini-4-hydrogen"
        self._make_unhealthy(model)
        calls = []

        def auth_failure(m):
            calls.append(m)
            raise FakeApiError(401, "unauthorized")

        with self.assertRaises(gw.SanitizedProviderError):
            gw.generate(
                auth_failure,
                [model, "gemini-3.8-flash"],
                min_tier=2,
                max_attempts=3,
            )
        self.assertEqual(calls, [model])
        self.assertNotIn(model, gw._PROBE_IN_FLIGHT)

    def test_healthy_call_does_not_reserve_probe(self):
        observed = []

        def call(m):
            observed.append(m in gw._PROBE_IN_FLIGHT)
            return "ok"

        result, used = gw.generate(call, ["gemini-3.8-flash"], min_tier=2)
        self.assertEqual((result, used), ("ok", "gemini-3.8-flash"))
        self.assertEqual(observed, [False])
        self.assertEqual(gw._PROBE_IN_FLIGHT, {})


if __name__ == "__main__":
    unittest.main()
