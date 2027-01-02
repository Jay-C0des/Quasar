"""Central AI gateway for Quasar."""
from __future__ import annotations

import inspect
import os
import random
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from dotenv import load_dotenv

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


_LOCK = threading.Lock()
_HEALTH: Dict[str, Dict[str, Any]] = {}

# Track in-flight recovery probes to prevent concurrent probing of the same model
_PROBE_IN_FLIGHT: Dict[str, float] = {}

# Track last recovery probe time per model for controlled recovery
_LAST_RECOVERY: Dict[str, float] = {}


def _health(model):
    with _LOCK:
        return _HEALTH.setdefault(model, {"failures": 0, "unhealthy_until": 0.0})


def is_healthy(model):
    h = _health(model)
    with _LOCK:
        if h["unhealthy_until"] and time.time() < h["unhealthy_until"]:
            return False
        if h["unhealthy_until"] and time.time() >= h["unhealthy_until"]:
            h["unhealthy_until"] = 0.0
            h["failures"] = 0
        return True


def record_success(model):
    h = _health(model)
    with _LOCK:
        h["failures"] = 0
        h["unhealthy_until"] = 0.0


def record_failure(model, transient, kind=None):
    if not transient:
        return
    if kind == "image_incompatible":
        return
    h = _health(model)
    with _LOCK:
        h["failures"] += 1
        if h["failures"] >= CB_THRESHOLD:
            h["unhealthy_until"] = time.time() + CB_COOLDOWN


def classify_error(exc):
    msg = str(exc).lower()
    code = getattr(exc, "code", None)
    try:
        code = int(code) if code is not None else None
    except (TypeError, ValueError):
        code = None
    if getattr(exc, "image_incompatible", False):
        return "image_incompatible"
    if getattr(exc, "empty_response", False):
        return "empty"
    if code == 429 or "429" in msg or "rate" in msg:
        return "rate_limit"
    if code == 503 or "503" in msg or "unavailable" in msg or "overload" in msg:
        return "unavailable"
    if code == 504 or "504" in msg or "timeout" in msg or "deadline" in msg:
        return "timeout"
    if code == 401 or "401" in msg or "unauthorized" in msg or "invalid api key" in msg:
        return "auth"
    if code == 400 or "400" in msg:
        return "bad_request"
    if code == 403 or "403" in msg or "permission" in msg:
        return "forbidden"
    if "disconnect" in msg or "connection" in msg or "network" in msg:
        return "network"
    return "unknown"


def is_transient(kind):
    return kind in ("rate_limit", "unavailable", "timeout", "network", "empty", "image_incompatible")


def classify_complexity(message, history=None):
    text = (message or "").lower()
    history = history or []
    advanced = ["derive", "derivation", "prove", "calculate", "compute", "multi-step",
                "schrodinger", "schrödinger", "numerical", "proof"]
    balanced = ["explain", "compare", "why", "how", "concept", "effect", "difference", "describe"]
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


def _reserve_recovery_probe(model):
    """Atomically reserve an in-flight recovery probe for ``model``.

    Returns True when this caller owns the probe. The reservation is kept for
    the duration of the provider call and must be released with
    ``_release_recovery_probe``. The global lock is released before returning,
    so it is never held across network/API calls.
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

    # Prefer healthy eligible models. If none are healthy, return all
    # eligible models so generate() can attempt controlled recovery probes.
    healthy_models = [mid for mid in eligible if is_healthy(mid)]
    if healthy_models:
        return healthy_models
    return eligible


def _call_with_timeout(call_fn, model, timeout_ms):
    """Call a generation callback, forwarding the deadline when supported."""
    try:
        params = [
            p for p in inspect.signature(call_fn).parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
    except (TypeError, ValueError):
        return call_fn(model)
    if len(params) >= 2:
        return call_fn(model, timeout_ms)
    return call_fn(model)


def generate(
    call_fn: Callable,
    models: List[str],
    min_tier: int = 2,
    max_attempts: int = None,
    attempt_timeout_ms: int = None,
    total_timeout_ms: int = None,
) -> Any:
    """Generate content with bounded retry and deadline propagation.

    ``attempt_timeout_ms`` and ``total_timeout_ms`` are optional overrides for
    testing. When omitted, the configured AI_GATEWAY_ATTEMPT_TIMEOUT and
    AI_GATEWAY_TOTAL_TIMEOUT_MS values are used (0 disables the gateway total
    budget, but the per-attempt provider timeout still applies).
    """
    if max_attempts is None:
        max_attempts = MAX_ATTEMPTS
    max_attempts = max(1, min(int(max_attempts), 10))

    if total_timeout_ms is None:
        total_timeout_ms = TOTAL_TIMEOUT_MS
    if attempt_timeout_ms is None:
        attempt_timeout_ms = ATTEMPT_TIMEOUT * 1000

    last_exc = None
    attempts = 0
    selected_model = models[0] if models else None
    started = time.perf_counter()

    for model in models:
        if attempts >= max_attempts:
            break
        if total_timeout_ms > 0:
            remaining_ms = total_timeout_ms - latency.elapsed_ms(started)
            if remaining_ms <= 0:
                latency.log_stage(
                    "fallback_budget",
                    latency.elapsed_ms(started),
                    success=False,
                    model=model,
                    selected_model=selected_model,
                    attempts=attempts,
                    total_timeout_ms=total_timeout_ms,
                    remaining_ms=0,
                    skipped_reason="budget_exhausted",
                )
                break
        else:
            remaining_ms = None

        probe_reserved = False
        if not is_healthy(model):
            # Unhealthy model: only one request at a time may run a recovery
            # probe. Reserve the probe before the provider call and release it
            # in the finally block below.
            if not _reserve_recovery_probe(model):
                continue
            probe_reserved = True

        attempt_start = time.perf_counter()
        effective_ms = attempt_timeout_ms
        if remaining_ms is not None:
            effective_ms = min(effective_ms, remaining_ms)
        try:
            attempts += 1
            result = _call_with_timeout(call_fn, model, effective_ms)
            record_success(model)
            latency.log_stage(
                "fallback_attempt",
                latency.elapsed_ms(attempt_start),
                success=True,
                model=model,
                selected_model=selected_model,
                attempt=attempts,
                max_attempts=max_attempts,
                recovery_probe=probe_reserved,
                effective_timeout_ms=effective_ms,
                remaining_ms=remaining_ms,
            )
            if probe_reserved:
                with _LOCK:
                    _LAST_RECOVERY[model] = time.time()
            return result, model
        except Exception as exc:
            kind = classify_error(exc)
            transient = is_transient(kind)
            latency.log_stage(
                "fallback_attempt",
                latency.elapsed_ms(attempt_start),
                success=False,
                model=model,
                selected_model=selected_model,
                attempt=attempts,
                max_attempts=max_attempts,
                recovery_probe=probe_reserved,
                error_kind=kind,
                transient=transient,
                effective_timeout_ms=effective_ms,
                remaining_ms=remaining_ms,
            )
            record_failure(model, transient, kind)
            last_exc = exc
            if kind in ("auth", "bad_request", "forbidden"):
                raise
            if kind == "timeout":
                # Exponential backoff with jitter for timeout errors
                delay = 0.2 + random.random() * 0.3
                if remaining_ms is not None:
                    delay = min(delay, max(0.0, (remaining_ms - 50) / 1000.0))
                if delay > 0:
                    time.sleep(delay)
            # For other transient errors, continue without delay (or could add backoff)
            # The loop will try the next model
            continue
        finally:
            if probe_reserved:
                _release_recovery_probe(model)

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("No eligible model available with sufficient reasoning capability.")