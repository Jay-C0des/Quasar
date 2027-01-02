"""Central AI gateway for Quasar.

All Gemini generation flows through this module so that:

* API keys are loaded once from a bounded set of environment slots and can be
  rotated on retryable failures.
* Key-level health is kept separate from model-level health.
* One coordinated key + model fallback pass shares a single deadline and
  forwards the effective per-attempt timeout (in milliseconds) to the Gemini
  SDK ``HttpOptions.timeout`` field.

Nothing in this module logs or returns raw API keys.
"""
from __future__ import annotations

import inspect
import math
import os
import random
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from google import genai
from google.genai import types

import latency

load_dotenv()


def _env_int(name, default):
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_bool(name, default=True):
    val = os.getenv(name)
    if val is None:
        return default
    return str(val).lower() in ("1", "true", "yes")


def _env_float(name, default):
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


MAX_ATTEMPTS = max(1, min(_env_int("AI_GATEWAY_MAX_ATTEMPTS", 2), 10))
FALLBACK_ENABLED = _env_bool("AI_GATEWAY_FALLBACK", True)
AUTO_ROUTING = _env_bool("AUTO_MODEL_ROUTING", True)
CB_THRESHOLD = _env_int("AI_CIRCUIT_BREAKER_THRESHOLD", 2)
CB_COOLDOWN = _env_int("AI_CIRCUIT_BREAKER_COOLDOWN", 60)
# Optional wall-clock budget across attempts (milliseconds). 0 disables the
# extra budget; per-attempt provider timeouts still bound each in-flight call.
ATTEMPT_TIMEOUT = max(1, min(_env_int("AI_GATEWAY_ATTEMPT_TIMEOUT", 20), 300))
ATTEMPT_TIMEOUT_MS = ATTEMPT_TIMEOUT * 1000
TOTAL_TIMEOUT_MS = max(0, _env_int("AI_GATEWAY_TOTAL_TIMEOUT_MS", 45000))
# Bounded number of provider calls for one coordinated SDK generation request.
MAX_PROVIDER_CALLS = max(1, min(_env_int("AI_GATEWAY_MAX_PROVIDER_CALLS", 12), 100))

# Maximum slot number for Gemini API key environment variables.
_MAX_GEMINI_KEY_SLOTS = 20


class AIConfigurationError(RuntimeError):
    """Raised when the gateway cannot make a provider call safely."""

    configuration_error = True


class EmptyGenerationError(RuntimeError):
    """Raised when a provider response has no user-visible text."""

    empty_response = True

    def __init__(self, model: str, finish_reason: Any = None, part_summary: Any = None):
        super().__init__(f"model {model} returned no user-visible text")
        self.model = model
        self.finish_reason = finish_reason
        self.part_summary = part_summary or []


# --- Multi-Gemini API key configuration ---
# Slot 1 maps to GEMINI_API_KEY; slots 2..20 map to GEMINI_API_KEY_2.._20.
# Empty and duplicate values are skipped without shifting real slot numbers.
_GEMINI_KEYS: List[str] = []
_KEY_INDEX: Dict[int, str] = {}
_KEY_SLOTS: set = set()
_KEY_HEALTH: Dict[int, Dict[str, Any]] = {}
_KEY_LOCK = threading.Lock()
_KEY_PROBE_IN_FLIGHT: Dict[int, float] = {}
_KEY_LAST_RECOVERY: Dict[int, float] = {}


def _key_env_name(slot: int) -> str:
    if slot == 1:
        return "GEMINI_API_KEY"
    return f"GEMINI_API_KEY_{slot}"


def _load_gemini_keys():
    """Load Gemini API keys from the bounded slot range 1..20.

    Slot 1 is ``GEMINI_API_KEY`` and slot ``N`` (2..20) is
    ``GEMINI_API_KEY_N``. Sparse numbering is supported and duplicate/empty
    values are ignored without renumbering later slots. Reloading resets all
    key health and probe state and only initialises health for configured keys.
    """
    global _GEMINI_KEYS, _KEY_INDEX, _KEY_SLOTS, _KEY_HEALTH
    global _KEY_PROBE_IN_FLIGHT, _KEY_LAST_RECOVERY

    keys: List[str] = []
    key_index: Dict[int, str] = {}
    slots: set = set()
    health: Dict[int, Dict[str, Any]] = {}
    seen = set()

    for slot in range(1, _MAX_GEMINI_KEY_SLOTS + 1):
        raw = os.getenv(_key_env_name(slot), "")
        key = raw.strip() if isinstance(raw, str) else ""
        if not key:
            continue
        if key in seen:
            continue
        seen.add(key)
        keys.append(key)
        key_index[slot] = key
        slots.add(slot)
        health[slot] = {"failures": 0, "unhealthy_until": 0.0}

    with _KEY_LOCK:
        _GEMINI_KEYS = keys
        _KEY_INDEX = key_index
        _KEY_SLOTS = slots
        _KEY_HEALTH = health
        _KEY_PROBE_IN_FLIGHT = {}
        _KEY_LAST_RECOVERY = {}


_load_gemini_keys()


def _create_shared_client():
    """Create one process-level SDK client without performing network I/O.

    The client's default key is overridden per request with the selected slot's
    key through ``HttpOptions.headers['x-goog-api-key']``. When no keys are
    configured, a non-secret placeholder keeps import/test patching working and
    the gateway refuses to dispatch provider calls beforehand.
    """
    initial_key = _GEMINI_KEYS[0] if _GEMINI_KEYS else "quasar-unconfigured-placeholder"
    try:
        return genai.Client(api_key=initial_key)
    except Exception:
        return genai.Client(api_key="quasar-unconfigured-placeholder")


client = _create_shared_client()


def _key_health(slot: int) -> Dict[str, Any]:
    with _KEY_LOCK:
        return _KEY_HEALTH.setdefault(slot, {"failures": 0, "unhealthy_until": 0.0})


def key_is_healthy(slot: int) -> bool:
    with _KEY_LOCK:
        h = _KEY_HEALTH.setdefault(slot, {"failures": 0, "unhealthy_until": 0.0})
        if h["unhealthy_until"] and time.time() < h["unhealthy_until"]:
            return False
        if h["unhealthy_until"] and time.time() >= h["unhealthy_until"]:
            h["unhealthy_until"] = 0.0
            h["failures"] = 0
        return True


def record_key_success(slot: int):
    with _KEY_LOCK:
        h = _KEY_HEALTH.setdefault(slot, {"failures": 0, "unhealthy_until": 0.0})
        h["failures"] = 0
        h["unhealthy_until"] = 0.0


def record_key_failure(slot: int, transient: bool = True, kind: Optional[str] = None):
    """Record a key-level failure only for retryable key/provider errors."""
    if kind == "auth":
        # An authentication failure is key-specific: mark the slot unhealthy so
        # it is not probed again immediately, but keep it bounded by cooldown.
        with _KEY_LOCK:
            h = _KEY_HEALTH.setdefault(slot, {"failures": 0, "unhealthy_until": 0.0})
            h["failures"] += 1
            h["unhealthy_until"] = time.time() + CB_COOLDOWN
        return
    if kind in (
        "auth",
        "bad_request",
        "forbidden",
        "model_not_found",
        "image_incompatible",
        "empty",
    ):
        return
    if not transient:
        return
    with _KEY_LOCK:
        h = _KEY_HEALTH.setdefault(slot, {"failures": 0, "unhealthy_until": 0.0})
        h["failures"] += 1
        if h["failures"] >= CB_THRESHOLD:
            h["unhealthy_until"] = time.time() + CB_COOLDOWN


def _reserve_key_probe(slot: int) -> bool:
    """Atomically reserve an in-flight recovery probe for an unhealthy key.

    The lock is released before any provider call is made.
    """
    now = time.time()
    with _KEY_LOCK:
        if slot in _KEY_PROBE_IN_FLIGHT:
            return False
        _KEY_PROBE_IN_FLIGHT[slot] = now
        _KEY_LAST_RECOVERY[slot] = now
        return True


def _release_key_probe(slot: int):
    with _KEY_LOCK:
        _KEY_PROBE_IN_FLIGHT.pop(slot, None)


def _configured_slots() -> List[int]:
    return sorted(_KEY_INDEX.keys())


def _image_marker_in(message: str) -> bool:
    if "does not support image input" in message:
        return True
    if "does not support images" in message:
        return True
    if "no image support" in message:
        return True
    if "image input" in message and "support" in message:
        return True
    if "image" in message and "support" in message and "input" in message:
        return True
    if "cannot read image" in message or "image not supported" in message:
        return True
    return False


def classify_error(exc) -> str:
    """Classify provider/SDK errors for key, model and deadline decisions."""
    msg = str(exc).lower()
    code = getattr(exc, "code", None)
    if code is None:
        code = getattr(exc, "status_code", None)
    try:
        code = int(code) if code is not None else None
    except (TypeError, ValueError):
        code = None

    if getattr(exc, "image_incompatible", False) or _image_marker_in(msg):
        return "image_incompatible"
    if getattr(exc, "empty_response", False):
        return "empty"
    if (
        code == 401
        or "unauthenticated" in msg
        or "invalid api key" in msg
        or "api key not valid" in msg
        or "api_key_invalid" in msg
        or "api key missing" in msg
    ):
        return "auth"
    if (
        code == 429
        or "429" in msg
        or "rate limit" in msg
        or "rate_limit" in msg
        or "resource_exhausted" in msg
        or "too many requests" in msg
    ):
        return "rate_limit"
    if (
        code == 503
        or "503" in msg
        or "service unavailable" in msg
        or "unavailable" in msg
        or "overload" in msg
    ):
        return "unavailable"
    if (
        code in (504, 408)
        or "504" in msg
        or "deadline" in msg
        or "timeout" in msg
        or "timed out" in msg
        or isinstance(exc, TimeoutError)
    ):
        return "timeout"
    if (
        code == 404
        or "model not found" in msg
        or "model_not_found" in msg
        or "not_found" in msg
        or "unsupported model" in msg
        or "model is not supported" in msg
    ):
        return "model_not_found"
    if code == 400 or "400" in msg or "invalid_argument" in msg or "bad request" in msg:
        return "bad_request"
    if (
        code == 403
        or "403" in msg
        or "forbidden" in msg
        or "permission denied" in msg
        or "permission_denied" in msg
    ):
        return "forbidden"
    if "disconnect" in msg or "connection" in msg or "network" in msg:
        return "network"
    return "unknown"


def classify_key_error(exc) -> str:
    return classify_error(exc)


def is_transient(kind: str) -> bool:
    return kind in (
        "rate_limit",
        "unavailable",
        "timeout",
        "network",
        "empty",
        "image_incompatible",
    )


def is_key_transient(kind: str) -> bool:
    return kind in ("rate_limit", "unavailable", "timeout", "network")


# --- Model-level health (separate from key-level health) ---
_LOCK = threading.Lock()
_HEALTH: Dict[str, Dict[str, Any]] = {}
_PROBE_IN_FLIGHT: Dict[str, float] = {}
_LAST_RECOVERY: Dict[str, float] = {}


def _health(model):
    with _LOCK:
        return _HEALTH.setdefault(model, {"failures": 0, "unhealthy_until": 0.0})


def is_healthy(model) -> bool:
    with _LOCK:
        h = _HEALTH.setdefault(model, {"failures": 0, "unhealthy_until": 0.0})
        if h["unhealthy_until"] and time.time() < h["unhealthy_until"]:
            return False
        if h["unhealthy_until"] and time.time() >= h["unhealthy_until"]:
            h["unhealthy_until"] = 0.0
            h["failures"] = 0
        return True


def record_success(model):
    with _LOCK:
        h = _HEALTH.setdefault(model, {"failures": 0, "unhealthy_until": 0.0})
        h["failures"] = 0
        h["unhealthy_until"] = 0.0


def record_failure(model, transient, kind=None):
    if not transient:
        return
    if kind == "image_incompatible":
        return
    with _LOCK:
        h = _HEALTH.setdefault(model, {"failures": 0, "unhealthy_until": 0.0})
        h["failures"] += 1
        if h["failures"] >= CB_THRESHOLD:
            h["unhealthy_until"] = time.time() + CB_COOLDOWN


def _reserve_recovery_probe(model):
    """Atomically reserve an in-flight recovery probe for ``model``.

    The global lock is released before returning, so it is never held across
    network/API calls.
    """
    now = time.time()
    with _LOCK:
        if model in _PROBE_IN_FLIGHT:
            return False
        _PROBE_IN_FLIGHT[model] = now
        _LAST_RECOVERY[model] = now
        return True


def _release_recovery_probe(model):
    with _LOCK:
        _PROBE_IN_FLIGHT.pop(model, None)


def classify_complexity(message, history=None):
    text = (message or "").lower()
    history = history or []
    advanced = [
        "derive",
        "derivation",
        "prove",
        "calculate",
        "compute",
        "multi-step",
        "schrodinger",
        "schrödinger",
        "numerical",
        "proof",
    ]
    balanced = [
        "explain",
        "compare",
        "why",
        "how",
        "concept",
        "effect",
        "difference",
        "describe",
    ]
    if any(k in text for k in advanced):
        tier = 3
    elif any(k in text for k in balanced):
        tier = 2
    elif len(text.split()) > 40:
        tier = 2
    else:
        tier = 1
    import re

    if "calculate" in text and re.search(r"\d", text):
        tier = max(tier, 3)
    if "in detail" in text or "detailed" in text:
        tier = max(tier, 2)
    if "derive" in text or "prove" in text:
        tier = 3
    if "now derive" in text or "now prove" in text:
        tier = 3
    if history:
        last_user = ""
        for h in reversed(history):
            if h.get("role") == "user":
                last_user = (h.get("text") or "").lower()
                break
        if any(k in last_user for k in advanced):
            tier = max(tier, 2)
    # shortening should not escalate
    if "shorter" in text or "brief" in text or "concise" in text:
        tier = min(tier, 2)
    return max(1, min(3, tier))


def fallback_chain(min_tier, requested_model=None, has_images=False):
    from model_registry import MODELS

    tier_models = {
        1: ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"],
        2: ["gemini-3.8-flash", "gemini-4-hydrogen", "gemini-3.6-flash"],
        3: ["gemini-4-hydrogen", "gemini-3.8-flash"],
    }
    chain = list(tier_models.get(min_tier, tier_models[2]))
    if requested_model:
        chain = [requested_model] + [m for m in chain if m != requested_model]

    def _eligible(mid):
        spec = MODELS.get(mid)
        if not spec:
            return False
        # A model that is not fallback-eligible may only be used when the
        # user explicitly selected it; it is never an automatic fallback.
        if mid != requested_model and not getattr(spec, "fallback_eligible", True):
            return False
        if not getattr(spec, "supports_generate_content", True):
            return False
        ct = getattr(spec, "capability_tier", None)
        if ct is not None and ct < min_tier:
            return False
        if has_images and not getattr(spec, "image_input", False):
            return False
        return True

    eligible = []
    seen = set()
    for mid in chain:
        if mid in seen or not _eligible(mid):
            continue
        seen.add(mid)
        eligible.append(mid)

    if not eligible:
        return []

    requested_eligible = requested_model if requested_model in eligible else None
    healthy_models = [mid for mid in eligible if is_healthy(mid)]

    if requested_eligible:
        # Explicitly selected model always remains the first attempt (including
        # when it needs a controlled recovery probe). Remaining healthy models
        # follow as fallbacks; if none are healthy, all eligible models remain
        # available as probe candidates.
        others = [mid for mid in eligible if mid != requested_eligible]
        if requested_eligible in healthy_models:
            return [requested_eligible] + [
                mid for mid in healthy_models if mid != requested_eligible
            ]
        healthy_others = [mid for mid in others if mid in healthy_models]
        return [requested_eligible] + (healthy_others if healthy_others else others)

    if healthy_models:
        return healthy_models
    return eligible


class SanitizedProviderError(Exception):
    """Provider failure with credentials removed from the message."""

    def __init__(self, kind: str, code: Optional[int] = None, model: Optional[str] = None):
        self.kind = kind
        self.code = code
        self.model = model
        self.empty_response = kind == "empty"
        self.image_incompatible = kind == "image_incompatible"
        super().__init__(f"AI provider {kind} error")


def _sanitize_provider_exception(exc: Exception, kind: str) -> Exception:
    code = getattr(exc, "code", None)
    try:
        code = int(code) if code is not None else None
    except (TypeError, ValueError):
        code = None
    sanitized = SanitizedProviderError(kind, code, getattr(exc, "model", None))
    for attr in ("empty_response", "finish_reason", "usage", "part_summary",
                  "image_incompatible", "model"):
        if hasattr(exc, attr):
            try:
                setattr(sanitized, attr, getattr(exc, attr))
            except Exception:
                pass
    return sanitized
    """Return a config copy with per-request key header and timeout."""
    headers = {"x-goog-api-key": api_key}
    timeout_ms = int(timeout_ms)
    if config is None:
        return types.GenerateContentConfig(
            http_options=types.HttpOptions(timeout=timeout_ms, headers=headers)
        )
    http_options = getattr(config, "http_options", None)
    if http_options is not None:
        existing_headers = dict(getattr(http_options, "headers", None) or {})
        existing_headers.update(headers)
        new_http = http_options.model_copy(
            update={"timeout": timeout_ms, "headers": existing_headers}
        )
    else:
        new_http = types.HttpOptions(timeout=timeout_ms, headers=headers)
    if hasattr(config, "model_copy"):
        return config.model_copy(update={"http_options": new_http})
    # Defensive fallback for lightweight config-like test doubles.
    return types.GenerateContentConfig(http_options=new_http)


def _extract_visible_text(response) -> str:
    text = (getattr(response, "text", None) or "").strip()
    if text:
        return text
    chunks = []
    for candidate in getattr(response, "candidates", None) or []:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", None) or []:
            if getattr(part, "thought", False):
                continue
            part_text = getattr(part, "text", None)
            if part_text:
                chunks.append(part_text)
    return "\n".join(c for c in chunks if c).strip()


def _default_response_parser(response, model):
    text = _extract_visible_text(response)
    if text:
        return text
    finish_reason = None
    candidates = getattr(response, "candidates", None) or []
    if candidates:
        finish_reason = getattr(candidates[0], "finish_reason", None)
    raise EmptyGenerationError(model, finish_reason)


def _call_with_timeout(call_fn, model, timeout_ms, api_key=None):
    """Invoke a legacy callback, forwarding timeout/key when supported."""
    try:
        params = [
            p
            for p in inspect.signature(call_fn).parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(
            p.kind == p.VAR_POSITIONAL for p in inspect.signature(call_fn).parameters.values()
        )
    except (TypeError, ValueError):
        params = []
        has_varargs = False

    if api_key is not None:
        try:
            names = {p.name for p in inspect.signature(call_fn).parameters.values()}
        except (TypeError, ValueError):
            names = set()
        if len(params) >= 3 or has_varargs:
            return call_fn(model, timeout_ms, api_key)
        if "key" in names:
            return call_fn(model, timeout_ms=timeout_ms, key=api_key)
        if "api_key" in names:
            return call_fn(model, timeout_ms=timeout_ms, api_key=api_key)
    if len(params) >= 2 or has_varargs:
        return call_fn(model, timeout_ms)
    if api_key is not None and _callable_accepts_key(call_fn):
        if len(inspect.signature(call_fn).parameters) >= 3:
            return call_fn(model, timeout_ms, api_key)
        return call_fn(model, timeout_ms)
    if len(inspect.signature(call_fn).parameters) >= 2:
        return call_fn(model, timeout_ms)
    return call_fn(model)


def _callable_accepts_key(call_fn) -> bool:
    try:
        params = list(inspect.signature(call_fn).parameters.values())
    except (TypeError, ValueError):
        return False
    positional = [
        p
        for p in params
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) >= 3:
        return True
    if any(p.kind == p.VAR_POSITIONAL for p in params):
        return True
    return any(p.name in ("key", "api_key") for p in params)


def _select_key_slot(key_slots: List[int], attempted_slots: set) -> Optional[int]:
    candidates = [
        slot
        for slot in key_slots
        if slot not in attempted_slots and slot in _KEY_INDEX
    ]
    if not candidates:
        return None
    for slot in candidates:
        if key_is_healthy(slot):
            return slot
    # All remaining keys are unhealthy: only choose one that can own a probe.
    with _KEY_LOCK:
        for slot in candidates:
            if slot not in _KEY_PROBE_IN_FLIGHT:
                return slot
    return None


def _effective_timeout_ms(attempt_timeout_ms: int, remaining_ms: Optional[float]) -> int:
    """Return the integer millisecond timeout for the next provider call.

    The effective timeout can never exceed either the per-attempt limit or the
    shared total budget. Rounding the remaining fractional millisecond up keeps
    the first call at the exact configured timeout while never exceeding the
    integer total budget.
    """
    attempt = max(1, int(attempt_timeout_ms))
    if remaining_ms is None:
        return attempt
    if remaining_ms <= 0:
        return 0
    return min(attempt, max(1, int(math.ceil(remaining_ms))))


def _timeout_backoff_delay(remaining_ms: Optional[float]) -> float:
    delay = 0.2 + random.random() * 0.3
    if remaining_ms is not None:
        budget = max(0.0, (remaining_ms - 50.0) / 1000.0)
        delay = min(delay, budget)
    return delay


_KEY_TRANSIENT_KINDS = {"rate_limit", "unavailable", "timeout", "network"}
_MODEL_TRANSIENT_KINDS = {
    "rate_limit",
    "unavailable",
    "timeout",
    "network",
    "empty",
}
_TERMINAL_KINDS = {"auth", "bad_request", "forbidden", "empty"}


def _run_coordinated(
    provider_call: Callable[[str, Optional[str], int], Any],
    models: List[str],
    *,
    min_tier: int,
    max_calls: int,
    attempt_timeout_ms: int,
    total_timeout_ms: int,
    selected_model: Optional[str],
    key_slots: Optional[List[int]],
    task: Optional[str] = None,
) -> Tuple[Any, str]:
    """Shared key + model fallback engine with one monotonic deadline."""
    last_exc = None
    calls = 0
    deadline_exhausted = False
    started_perf: Optional[float] = None
    started_mono: Optional[float] = None

    def _elapsed_ms() -> float:
        if started_perf is None or started_mono is None:
            return 0.0
        perf_elapsed = (time.perf_counter() - started_perf) * 1000.0
        mono_elapsed = (time.monotonic() - started_mono) * 1000.0
        return max(perf_elapsed, mono_elapsed)

    def _start_deadline():
        nonlocal started_perf, started_mono
        if started_perf is None:
            started_perf = time.perf_counter()
            started_mono = time.monotonic()

    def _remaining_budget() -> Optional[float]:
        if total_timeout_ms <= 0:
            return None
        remaining = total_timeout_ms - _elapsed_ms()
        return remaining

    def _log_budget(model: str, reason: str = "budget_exhausted"):
        latency.log_stage(
            "fallback_budget",
            _elapsed_ms(),
            success=False,
            model=model,
            selected_model=selected_model,
            attempts=calls,
            total_timeout_ms=total_timeout_ms,
            remaining_ms=0,
            skipped_reason=reason,
        )

    for model in models:
        if calls >= max_calls or deadline_exhausted:
            break
        attempted_slots: set = set()
        model_exhausted = False

        while calls < max_calls and not model_exhausted:
            if total_timeout_ms > 0:
                _start_deadline()
                remaining_ms = _remaining_budget()
                if remaining_ms is None or remaining_ms <= 0:
                    _log_budget(model)
                    deadline_exhausted = True
                    break
            else:
                remaining_ms = None

            slot: Optional[int] = None
            key: Optional[str] = None
            key_probe_reserved = False
            model_probe_reserved = False
            effective_ms = _effective_timeout_ms(attempt_timeout_ms, remaining_ms)

            if key_slots:
                slot = _select_key_slot(key_slots, attempted_slots)
                if slot is None:
                    break
                key = _KEY_INDEX.get(slot)
                if not key:
                    attempted_slots.add(slot)
                    continue
                if not key_is_healthy(slot):
                    if not _reserve_key_probe(slot):
                        attempted_slots.add(slot)
                        continue
                    key_probe_reserved = True

            try:
                if not is_healthy(model):
                    if not _reserve_recovery_probe(model):
                        model_exhausted = True
                        break
                    model_probe_reserved = True

                # Re-check the shared deadline immediately before dispatch.
                if total_timeout_ms > 0:
                    remaining_ms = _remaining_budget()
                    if remaining_ms is None or remaining_ms <= 0:
                        _log_budget(model)
                        deadline_exhausted = True
                        break
                    effective_ms = _effective_timeout_ms(attempt_timeout_ms, remaining_ms)
                    if effective_ms <= 0:
                        _log_budget(model)
                        deadline_exhausted = True
                        break
                else:
                    remaining_ms = None
                    effective_ms = _effective_timeout_ms(attempt_timeout_ms, None)

                calls += 1
                attempt_start = time.perf_counter()
                try:
                    result = provider_call(model, key, effective_ms)
                except Exception as exc:
                    kind = classify_error(exc)
                    key_transient = kind in _KEY_TRANSIENT_KINDS
                    model_transient = kind in _MODEL_TRANSIENT_KINDS
                    latency.log_stage(
                        "fallback_attempt",
                        latency.elapsed_ms(attempt_start),
                        success=False,
                        model=model,
                        selected_model=selected_model,
                        attempt=calls,
                        max_attempts=max_calls,
                        recovery_probe=model_probe_reserved,
                        key_slot=slot,
                        key_recovery_probe=key_probe_reserved,
                        error_kind=kind,
                        transient=is_transient(kind),
                        effective_timeout_ms=effective_ms,
                        remaining_ms=remaining_ms,
                        task=task,
                    )
                    if key_slots and slot is not None and key_transient:
                        record_key_failure(slot, True, kind)
                    record_failure(model, model_transient, kind)
                    last_exc = exc
                    if key_slots and slot is not None:
                        attempted_slots.add(slot)

                    if kind == "auth":
                        if key_slots and slot is not None:
                            record_key_failure(slot, False, "auth")
                            attempted_slots.add(slot)
                            if _select_key_slot(key_slots, attempted_slots) is not None:
                                continue
                        raise _sanitize_provider_exception(exc, kind) from None

                    if kind == "forbidden":
                        # Model-level permission denial is not recoverable by
                        # key rotation unless the error names a key/credential.
                        key_specific = bool(
                            re.search(r"\b(api[ -]?key|credential|authentication)\b",
                                      str(exc).lower())
                        )
                        if (key_slots and slot is not None and key_specific
                                and _select_key_slot(key_slots, attempted_slots) is not None):
                            attempted_slots.add(slot)
                            continue
                        raise _sanitize_provider_exception(exc, kind) from None

                    if kind in ("bad_request", "empty"):
                        raise _sanitize_provider_exception(exc, kind) from None

                    if kind == "timeout":
                        current_remaining = _remaining_budget()
                        delay = _timeout_backoff_delay(current_remaining)
                        if delay > 0:
                            time.sleep(delay)
                        if deadline_exhausted:
                            raise

                    if key_slots and key_transient:
                        # Rotate to the next unattempted key for this model.
                        continue

                    # Any other non-terminal error (model-not-found,
                    # image-incompatible, unsupported model, unknown) moves to
                    # the next eligible model without rotating keys.
                    model_exhausted = True
                    continue

                if key_slots and slot is not None:
                    record_key_success(slot)
                record_success(model)
                if model_probe_reserved:
                    with _LOCK:
                        _LAST_RECOVERY[model] = time.time()
                latency.log_stage(
                    "fallback_attempt",
                    latency.elapsed_ms(attempt_start),
                    success=True,
                    model=model,
                    selected_model=selected_model,
                    attempt=calls,
                    max_attempts=max_calls,
                    recovery_probe=model_probe_reserved,
                    key_slot=slot,
                    key_recovery_probe=key_probe_reserved,
                    effective_timeout_ms=effective_ms,
                    remaining_ms=remaining_ms,
                    task=task,
                )
                return result, model
            finally:
                if model_probe_reserved:
                    _release_recovery_probe(model)
                if key_probe_reserved and slot is not None:
                    _release_key_probe(slot)

        if deadline_exhausted:
            break

    if last_exc is not None:
        raise _sanitize_provider_exception(last_exc, classify_error(last_exc)) from None
    if deadline_exhausted:
        raise TimeoutError("Generation deadline exceeded before provider call")
    raise RuntimeError("No eligible model available with sufficient reasoning capability.")


def generate(
    call_fn: Callable,
    models: List[str],
    min_tier: int = 2,
    max_attempts: int = None,
    attempt_timeout_ms: int = None,
    total_timeout_ms: int = None,
) -> Any:
    """Generate content via a callback with bounded retry and deadlines.

    This preserves the callback-based gateway contract used by callers/tests.
    Production SDK calls use :func:`generate_content` which shares the same
    coordinated key + model engine. A callback that accepts a third ``key``
    argument participates in key rotation when keys are configured.
    """
    if max_attempts is None:
        max_attempts = MAX_ATTEMPTS
    max_attempts = max(1, min(int(max_attempts), 10))

    if total_timeout_ms is None:
        total_timeout_ms = TOTAL_TIMEOUT_MS
    if attempt_timeout_ms is None:
        attempt_timeout_ms = ATTEMPT_TIMEOUT * 1000

    key_slots = None
    if _callable_accepts_key(call_fn):
        if not _configured_slots():
            raise AIConfigurationError(
                "No Gemini API keys are configured. Set GEMINI_API_KEY or "
                "GEMINI_API_KEY_2 through GEMINI_API_KEY_20."
            )
        key_slots = _configured_slots()

    model_list = list(models or [])
    selected_model = model_list[0] if model_list else None

    def provider_call(model: str, api_key: Optional[str], timeout_ms: int):
        return _call_with_timeout(call_fn, model, timeout_ms, api_key=api_key)

    return _run_coordinated(
        provider_call,
        model_list,
        min_tier=min_tier,
        max_calls=max_attempts,
        attempt_timeout_ms=int(attempt_timeout_ms),
        total_timeout_ms=int(total_timeout_ms) if total_timeout_ms else 0,
        selected_model=selected_model,
        key_slots=key_slots,
        task=None,
    )


def _apply_request_options(config, api_key: str, timeout_ms: int):
    """Return a config copy with per-request key header and timeout."""
    headers = {"x-goog-api-key": api_key}
    timeout_ms = int(timeout_ms)
    if config is None:
        return types.GenerateContentConfig(
            http_options=types.HttpOptions(timeout=timeout_ms, headers=headers)
        )
    http_options = getattr(config, "http_options", None)
    if http_options is not None:
        existing_headers = dict(getattr(http_options, "headers", None) or {})
        existing_headers.update(headers)
        new_http = http_options.model_copy(
            update={"timeout": timeout_ms, "headers": existing_headers}
        )
    else:
        new_http = types.HttpOptions(timeout=timeout_ms, headers=headers)
    if hasattr(config, "model_copy"):
        return config.model_copy(update={"http_options": new_http})
    return types.GenerateContentConfig(http_options=new_http)


def generate_content(
    selected_model: Optional[str] = None,
    *,
    min_tier: Optional[int] = None,
    contents: Any = None,
    config: Any = None,
    config_factory: Optional[Callable[[str, int], Any]] = None,
    has_images: bool = False,
    attempt_timeout_ms: Optional[int] = None,
    total_timeout_ms: Optional[int] = None,
    max_attempts: Optional[int] = None,
    task: Optional[str] = None,
    client: Any = None,
    response_parser: Optional[Callable[[Any, str], str]] = None,
    call_fn: Optional[Callable] = None,
    models: Optional[List[str]] = None,
) -> Tuple[str, str]:
    """Coordinated Gemini generation operation (keys + models + deadline).

    ``selected_model`` is validated and kept as the first eligible attempt.
    ``config_factory(model, timeout_ms)`` builds the model-appropriate request
    config; the gateway then sets the per-request key header and effective
    ``HttpOptions.timeout`` (milliseconds) immediately before the SDK call.
    ``call_fn``/``models`` are accepted only for backward-compatible callback
    delegations and are not used on the SDK path.
    """
    if call_fn is not None:
        return generate(
            call_fn,
            models or ([selected_model] if selected_model else []),
            min_tier=min_tier if min_tier is not None else 2,
            max_attempts=max_attempts,
            attempt_timeout_ms=attempt_timeout_ms,
            total_timeout_ms=total_timeout_ms,
        )

    if not _configured_slots():
        raise AIConfigurationError(
            "No Gemini API keys are configured. Set GEMINI_API_KEY or "
            "GEMINI_API_KEY_2 through GEMINI_API_KEY_20."
        )

    if not isinstance(selected_model, str) or not selected_model.strip():
        raise ValueError("A valid model must be selected for generation.")
    selected_model = selected_model.strip()

    from model_registry import get_model

    spec = get_model(selected_model)
    if spec is None or not getattr(spec, "supports_generate_content", False):
        raise ValueError(f"Unsupported model for generation: {selected_model}")

    if min_tier is None:
        min_tier = getattr(spec, "capability_tier", 2) or 2
    try:
        min_tier = int(min_tier)
    except (TypeError, ValueError):
        raise ValueError("min_tier must be an integer") from None
    if min_tier < 1 or min_tier > 3:
        raise ValueError("min_tier must be between 1 and 3")

    if FALLBACK_ENABLED:
        chain = fallback_chain(
            min_tier, requested_model=selected_model, has_images=has_images
        )
    else:
        chain = [
            mid
            for mid in fallback_chain(
                min_tier, requested_model=selected_model, has_images=has_images
            )
            if mid == selected_model
        ]
    if not chain:
        raise ValueError(
            f"No eligible model available for {selected_model} at tier {min_tier}."
        )

    if attempt_timeout_ms is None:
        attempt_timeout_ms = ATTEMPT_TIMEOUT_MS
    if total_timeout_ms is None:
        total_timeout_ms = TOTAL_TIMEOUT_MS
    per_attempt_ms = max(1, int(attempt_timeout_ms))
    total_ms = max(0, int(total_timeout_ms))

    if max_attempts is None:
        max_calls = MAX_PROVIDER_CALLS
    else:
        max_calls = max(1, min(int(max_attempts), 100))

    active_client = client if client is not None else globals()["client"]
    parser = response_parser or _default_response_parser
    key_slots = _configured_slots()

    def provider_call(model: str, api_key: Optional[str], effective_timeout_ms: int):
        if config_factory is not None:
            base_config = config_factory(model, effective_timeout_ms)
        elif config is not None:
            base_config = config
        else:
            base_config = types.GenerateContentConfig()
        request_config = _apply_request_options(
            base_config, api_key or "", effective_timeout_ms
        )
        try:
            response = active_client.models.generate_content(
                model=model,
                contents=contents,
                config=request_config,
            )
            return parser(response, model)
        except Exception as exc:
            kind = classify_error(exc)
            raise _sanitize_provider_exception(exc, kind) from None

    return _run_coordinated(
        provider_call,
        list(chain),
        min_tier=min_tier,
        max_calls=max_calls,
        attempt_timeout_ms=per_attempt_ms,
        total_timeout_ms=total_ms,
        selected_model=selected_model,
        key_slots=key_slots,
        task=task,
    )
