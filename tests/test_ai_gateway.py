import os
import sys
import time
import unittest
from unittest import mock
import httpx

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import ai_gateway as gw
import step5_generate


class FakeApiError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class TestErrorClassification(unittest.TestCase):
    def test_empty_response(self):
        exc = step5_generate.EmptyResponseError("m")
        self.assertEqual(gw.classify_error(exc), "empty")

    def test_image_incompatible(self):
        exc = FakeApiError(400, "does not support image input")
        exc.image_incompatible = True
        self.assertEqual(gw.classify_error(exc), "image_incompatible")

    def test_401(self):
        self.assertEqual(gw.classify_error(FakeApiError(401, "unauthorized")), "auth")

    def test_400(self):
        self.assertEqual(gw.classify_error(FakeApiError(400, "bad")), "bad_request")

    def test_429(self):
        self.assertEqual(gw.classify_error(FakeApiError(429, "rate")), "rate_limit")


class TestCircuitBreaker(unittest.TestCase):
    def setUp(self):
        gw._HEALTH.clear()

    def test_threshold_and_recovery(self):
        gw.record_failure("m", True, "rate_limit")
        gw.record_failure("m", True, "rate_limit")
        self.assertFalse(gw.is_healthy("m"))
        # simulate cooldown expiry
        gw._HEALTH["m"]["unhealthy_until"] = 0
        self.assertTrue(gw.is_healthy("m"))

    def test_success_resets(self):
        gw.record_failure("m", True, "rate_limit")
        gw.record_success("m")
        h = gw._health("m")
        self.assertEqual(h["failures"], 0)

    def test_image_does_not_count(self):
        gw.record_failure("m", True, "image_incompatible")
        self.assertTrue(gw.is_healthy("m"))
        self.assertEqual(gw._health("m")["failures"], 0)


class TestFallbackChain(unittest.TestCase):
    def setUp(self):
        gw._HEALTH.clear()

    def test_min_tier_enforced(self):
        chain = gw.fallback_chain(3, requested_model="gemini-3.5-flash-lite", has_images=False)
        self.assertNotIn("gemini-3.5-flash-lite", chain)

    def test_image_filters_text_only(self):
        chain = gw.fallback_chain(1, requested_model="gemini-3.5-flash-lite", has_images=True)
        self.assertNotIn("gemini-3.5-flash-lite", chain)


class TestGenerate(unittest.TestCase):
    def setUp(self):
        gw._HEALTH.clear()
        self._old_max = gw.MAX_ATTEMPTS

    def tearDown(self):
        gw.MAX_ATTEMPTS = self._old_max
        gw._HEALTH.clear()

    def test_fallback_on_429(self):
        calls = []

        def call_fn(model, timeout_ms=None):
            calls.append(model)
            if model == "gemini-4-hydrogen":
                raise FakeApiError(429, "rate")
            return "ok"

        models = ["gemini-4-hydrogen", "gemini-3.8-flash"]
        # make call_fn succeed on second
        def cf(model, timeout_ms=None):
            calls.append(model)
            if len(calls) == 1:
                raise FakeApiError(429, "rate")
            return "ok"

        res, used = gw.generate(cf, models, min_tier=2)
        self.assertEqual(res, "ok")
        self.assertEqual(used, "gemini-3.8-flash")

    def test_auth_raises(self):
        def cf(model, timeout_ms=None):
            raise FakeApiError(401, "auth")
        with self.assertRaises(gw.SanitizedProviderError):
            gw.generate(cf, ["gemini-4-hydrogen"], min_tier=3)

    def test_max_attempts(self):
        os.environ["AI_GATEWAY_MAX_ATTEMPTS"] = "1"
        # reload not needed; gw.MAX_ATTEMPTS fixed at import; patch
        gw.MAX_ATTEMPTS = 1

        def cf(model, timeout_ms=None):
            raise FakeApiError(503, "svc")
        with self.assertRaises(gw.SanitizedProviderError):
            gw.generate(cf, ["gemini-4-hydrogen", "gemini-3.8-flash"], min_tier=2)
        gw.MAX_ATTEMPTS = 3


class TestImageFallback(unittest.TestCase):
    def test_preserves_attachments_and_order(self):
        gw._HEALTH.clear()
        files = [{"fileData": "Zm9v", "fileMime": "image/png"}]
        seen = []

        def call_fn(model, timeout_ms=None):
            seen.append((model, files))
            if len(seen) == 1:
                exc = FakeApiError(400, "does not support image input")
                exc.image_incompatible = True
                raise exc
            return "ok"

        res, used = gw.generate(call_fn, ["gemini-3.5-flash-lite", "gemini-3.8-flash"], min_tier=1)
        self.assertEqual(res, "ok")
        self.assertEqual(used, "gemini-3.8-flash")
        for _, f in seen:
            self.assertEqual(f, files)

    def test_no_eligible_model(self):
        gw._HEALTH.clear()
        files = [{"fileData": "Zm9v", "fileMime": "image/png"}]

        def call_fn(model, timeout_ms=None):
            exc = FakeApiError(400, "does not support image input")
            exc.image_incompatible = True
            raise exc

        with self.assertRaises(gw.SanitizedProviderError):
            gw.generate(call_fn, ["gemini-3.5-flash-lite"], min_tier=1)


class TestDeadlines(unittest.TestCase):
    def setUp(self):
        gw._HEALTH.clear()

    def tearDown(self):
        gw._HEALTH.clear()

    def test_effective_timeout_never_exceeds_budget(self):
        seen = []

        def cf(model, timeout_ms=None):
            seen.append(timeout_ms)
            return "ok"

        gw.generate(cf, ["gemini-4-hydrogen"], min_tier=2,
                   attempt_timeout_ms=20000, total_timeout_ms=10000)
        self.assertLessEqual(seen[0], 10000)

    def test_total_budget_limits_second_attempt(self):
        calls = []

        def cf(model, timeout_ms=None):
            calls.append(model)
            if len(calls) == 1:
                time.sleep(0.12)
                raise FakeApiError(504, "timeout")
            return "ok"

        with self.assertRaises(gw.SanitizedProviderError):
            gw.generate(cf, ["gemini-4-hydrogen", "gemini-3.8-flash"], min_tier=2,
                       attempt_timeout_ms=2000, total_timeout_ms=100)
        self.assertEqual(calls, ["gemini-4-hydrogen"])

    def test_disabled_total_uses_attempt_timeout(self):
        seen = []

        def cf(model, timeout_ms=None):
            seen.append(timeout_ms)
            return "ok"

        gw.generate(cf, ["gemini-4-hydrogen"], min_tier=2,
                   attempt_timeout_ms=20000, total_timeout_ms=0)
        self.assertEqual(seen[0], 20000)

    def test_primary_timeout_fallback_success(self):
        calls = []

        def cf(model, timeout_ms=None):
            calls.append((model, timeout_ms))
            if len(calls) == 1:
                raise FakeApiError(504, "timeout")
            return "ok"

        res, used = gw.generate(cf, ["gemini-4-hydrogen", "gemini-3.8-flash"], min_tier=2,
                               attempt_timeout_ms=2000, total_timeout_ms=5000)
        self.assertEqual(res, "ok")
        self.assertEqual(used, "gemini-3.8-flash")
        self.assertEqual(len(calls), 2)

    def test_both_timeouts(self):
        def cf(model, timeout_ms=None):
            raise FakeApiError(504, "timeout")

        with self.assertRaises(gw.SanitizedProviderError):
            gw.generate(cf, ["gemini-4-hydrogen", "gemini-3.8-flash"], min_tier=2,
                       attempt_timeout_ms=2000, total_timeout_ms=5000)

    def test_permanent_error_no_retry(self):
        calls = []

        def cf(model, timeout_ms=None):
            calls.append(model)
            raise FakeApiError(401, "auth")

        with self.assertRaises(gw.SanitizedProviderError):
            gw.generate(cf, ["gemini-4-hydrogen", "gemini-3.8-flash"], min_tier=2,
                       attempt_timeout_ms=2000, total_timeout_ms=5000)
        self.assertEqual(len(calls), 1)


class TestGenerationIntegration(unittest.TestCase):
    def test_question_generation_passes_deadlines(self):
        captured = {}

        def fake_generate_content(selected_model, min_tier, contents, config_factory,
                                  has_images, attempt_timeout_ms, total_timeout_ms, client,
                                  response_parser):
            captured.update({
                "attempt_timeout_ms": attempt_timeout_ms,
                "total_timeout_ms": total_timeout_ms,
                "selected_model": selected_model,
                "min_tier": min_tier,
            })
            return "ok", "gemini-4-hydrogen"

        with mock.patch.object(gw, "generate_content", side_effect=fake_generate_content):
            step5_generate._generate(
                "prompt", "gemini-4-hydrogen", 0.2, 1000, timeout=90000, min_tier=3
            )
        self.assertEqual(captured["attempt_timeout_ms"], 20000)
        self.assertEqual(captured["total_timeout_ms"], 45000)


class TestKeyRotation(unittest.TestCase):
    def setUp(self):
        self._orig_keys = gw._GEMINI_KEYS
        self._orig_index = gw._KEY_INDEX
        gw._KEY_HEALTH.clear()
        gw._GEMINI_KEYS = ["key-one", "key-two"]
        gw._KEY_INDEX = {1: "key-one", 2: "key-two"}

    def tearDown(self):
        gw._KEY_HEALTH.clear()
        gw._GEMINI_KEYS = self._orig_keys
        gw._KEY_INDEX = self._orig_index

    def _run(self, provider, max_calls=4, total=5000):
        return gw._run_coordinated(
            provider,
            ["gemini-3.8-flash"],
            min_tier=2,
            max_calls=max_calls,
            attempt_timeout_ms=2000,
            total_timeout_ms=total,
            selected_model="gemini-3.8-flash",
            key_slots=[1, 2],
        )

    def test_primary_auth_fails_secondary_succeeds(self):
        calls = []

        def provider(model, api_key, timeout_ms):
            calls.append(api_key)
            if api_key == "key-one":
                raise FakeApiError(401, "unauthorized")
            return "ok"

        res, used = self._run(provider)
        self.assertEqual(res, "ok")
        self.assertEqual(calls, ["key-one", "key-two"])
        self.assertFalse(gw.key_is_healthy(1))
        self.assertTrue(gw.key_is_healthy(2))

    def test_all_keys_auth_fails_cleanly(self):
        calls = []

        def provider(model, api_key, timeout_ms):
            calls.append(api_key)
            raise FakeApiError(401, "unauthorized")

        with self.assertRaises(gw.SanitizedProviderError):
            self._run(provider, max_calls=4)
        self.assertEqual(calls, ["key-one", "key-two"])

    def test_transient_429_rotates_key(self):
        calls = []

        def provider(model, api_key, timeout_ms):
            calls.append(api_key)
            if len(calls) == 1:
                raise FakeApiError(429, "rate limit")
            return "ok"

        res, _ = self._run(provider)
        self.assertEqual(res, "ok")
        self.assertEqual(calls, ["key-one", "key-two"])

    def test_success_resets_key_health(self):
        gw.record_key_failure(1, True, "rate_limit")
        gw.record_key_failure(1, True, "rate_limit")
        self.assertFalse(gw.key_is_healthy(1))
        gw.record_key_success(1)
        self.assertTrue(gw.key_is_healthy(1))

    def test_failed_key_health_recorded(self):
        gw.record_key_failure(1, False, "auth")
        self.assertFalse(gw.key_is_healthy(1))
        self.assertEqual(gw._KEY_HEALTH[1]["failures"], 1)

    def test_no_key_in_exception_or_logs(self):
        import io
        from contextlib import redirect_stdout
        import traceback
        out = io.StringIO()
        calls = []

        def provider(model, api_key, timeout_ms):
            calls.append(api_key)
            if len(calls) == 1:
                raise FakeApiError(401, "bad key key-one")
            raise FakeApiError(401, "bad key key-two")

        with redirect_stdout(out):
            try:
                self._run(provider, max_calls=4)
            except Exception as exc:
                tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        self.assertNotIn("key-one", out.getvalue())
        self.assertNotIn("key-two", out.getvalue())
        self.assertNotIn("key-one", tb)
        self.assertNotIn("key-two", tb)
        self.assertEqual(calls, ["key-one", "key-two"])


class TestSdkBoundary(unittest.TestCase):
    def test_sdk_sends_rotated_key_with_mock_transport(self):
        import httpx
        from google import genai
        from google.genai import types

        seen = []

        def handler(request):
            seen.append(request.headers.get("x-goog-api-key"))
            body = {
                "candidates": [{
                    "content": {"parts": [{"text": "ok"}], "role": "model"},
                    "finishReason": "STOP",
                }]
            }
            return httpx.Response(200, json=body)

        client = genai.Client(
            api_key="default-key",
            http_options=types.HttpOptions(
                httpx_client=httpx.Client(transport=httpx.MockTransport(handler))
            ),
        )
        config = types.GenerateContentConfig(
            http_options=types.HttpOptions(
                headers={"x-goog-api-key": "rotated-key"}, timeout=1000
            )
        )
        result = client.models.generate_content(
            model="gemini-2.0-flash", contents="hi", config=config
        )
        self.assertEqual(result.text, "ok")
        self.assertEqual(seen, ["rotated-key"])


class TestSdkHeaderOverride(unittest.TestCase):
    def test_per_request_header_overrides_default_key(self):
        from google import genai
        from google.genai import types as gtypes
        client = genai.Client(api_key="default-key")
        config = gtypes.GenerateContentConfig()
        result = gw._apply_request_options(config, "rotated-key", 20000)
        self.assertEqual(
            result.http_options.headers["x-goog-api-key"], "rotated-key"
        )


class TestGenerateContentRotation(unittest.TestCase):
    def setUp(self):
        gw._KEY_HEALTH.clear()
        gw._HEALTH.clear()
        self._orig_keys = gw._GEMINI_KEYS
        self._orig_index = gw._KEY_INDEX
        gw._GEMINI_KEYS = ["key-one", "key-two"]
        gw._KEY_INDEX = {1: "key-one", 2: "key-two"}
        self._seen = []

    def tearDown(self):
        gw._KEY_HEALTH.clear()
        gw._HEALTH.clear()
        gw._GEMINI_KEYS = self._orig_keys
        gw._KEY_INDEX = self._orig_index

    def _run(self, handler, model="gemini-3.8-flash"):
        import httpx
        from google import genai
        from google.genai import types

        def transport_handler(request):
            self._seen.append(request.headers.get("x-goog-api-key"))
            return handler(request)

        client = genai.Client(
            api_key="default-key",
            http_options=types.HttpOptions(
                httpx_client=httpx.Client(transport=httpx.MockTransport(transport_handler))
            ),
        )

        def cfg_factory(model, timeout_ms):
            return types.GenerateContentConfig(
                http_options=types.HttpOptions(timeout=timeout_ms)
            )

        return gw.generate_content(
            model,
            min_tier=2,
            contents="q",
            config_factory=cfg_factory,
            attempt_timeout_ms=2000,
            total_timeout_ms=5000,
            client=client,
        )

    def test_401_rotates_primary_to_secondary(self):
        def handler(request):
            if request.headers.get("x-goog-api-key") == "key-one":
                return httpx.Response(401, json={"error": {"code": 401, "message": "invalid api key", "status": "UNAUTHENTICATED"}})
            return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]})

        res, used = self._run(handler)
        self.assertEqual(res, "ok")
        self.assertEqual(used, "gemini-3.8-flash")
        self.assertEqual(self._seen, ["key-one", "key-two"])

    def test_429_rotates_key(self):
        def handler(request):
            if request.headers.get("x-goog-api-key") == "key-one":
                return httpx.Response(429, json={"error": {"code": 429, "message": "rate limit", "status": "RESOURCE_EXHAUSTED"}})
            return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]})

        res, _ = self._run(handler)
        self.assertEqual(res, "ok")
        self.assertEqual(self._seen, ["key-one", "key-two"])

    def test_all_keys_401_sanitised(self):
        def handler(request):
            return httpx.Response(401, json={"error": {"code": 401, "message": "invalid api key key-one key-two", "status": "UNAUTHENTICATED"}})

        with self.assertRaises(gw.SanitizedProviderError) as ctx:
            self._run(handler)
        self.assertNotIn("key-one", str(ctx.exception))
        self.assertNotIn("key-two", str(ctx.exception))
        import traceback
        tb = "".join(traceback.format_exception(type(ctx.exception), ctx.exception, ctx.exception.__traceback__))
        self.assertNotIn("key-one", tb)
        self.assertNotIn("key-two", tb)
        self.assertEqual(self._seen, ["key-one", "key-two"])

    def test_model_level_403_does_not_rotate_key(self):
        def handler(request):
            return httpx.Response(403, json={"error": {"code": 403, "message": "permission denied for this model", "status": "PERMISSION_DENIED"}})

        with self.assertRaises(gw.SanitizedProviderError):
            self._run(handler)
        self.assertEqual(self._seen, ["key-one"])

    def test_key_specific_403_rotates(self):
        def handler(request):
            if request.headers.get("x-goog-api-key") == "key-one":
                return httpx.Response(403, json={"error": {"code": 403, "message": "invalid api key", "status": "PERMISSION_DENIED"}})
            return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}]})

        res, _ = self._run(handler)
        self.assertEqual(res, "ok")
        self.assertEqual(self._seen, ["key-one", "key-two"])


class TestConfig(unittest.TestCase):
    ENV_NAME = "QUASAR_TEST_ENV_BOOL"

    def test_env_bool_true_values(self):
        for value in ("1", "true", "TRUE", "True", "yes", "YES"):
            with self.subTest(value=value):
                with mock.patch.dict(os.environ, {self.ENV_NAME: value}, clear=False):
                    self.assertTrue(gw._env_bool(self.ENV_NAME, False))

    def test_env_bool_false_values(self):
        for value in ("0", "false", "FALSE", "no", "off", ""):
            with self.subTest(value=value):
                with mock.patch.dict(os.environ, {self.ENV_NAME: value}, clear=False):
                    self.assertFalse(gw._env_bool(self.ENV_NAME, True))

    def test_env_bool_missing_uses_default(self):
        clean_env = os.environ.copy()
        clean_env.pop(self.ENV_NAME, None)
        with mock.patch.dict(os.environ, clean_env, clear=True):
            self.assertTrue(gw._env_bool(self.ENV_NAME, True))
            self.assertFalse(gw._env_bool(self.ENV_NAME, False))


if __name__ == "__main__":
    unittest.main()