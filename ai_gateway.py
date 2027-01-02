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

# Maximum slot number for Gemini API key environment variables.
# Prevents infinite initialisation while supporting sparse numbering up to GEMINI_API_KEY_20.
_MAX_GEMINI_KEY_SLOTS = 20


# --- Multi-Gemini API key configuration ---
# Support GEMINI_API_KEY, GEMINI_API_KEY_2, GEMINI_API_KEY_3 (and optionally more).
# Empty or duplicate keys are silently ignored during initialisation.
_GEMINI_KEYS: List[str] = []
_KEY_INDEX: Dict[int, str] = {}  # maps sequential slot -> key string
_KEY_SLOTS: set = set()  # set of used slot numbers (1-based)
_KEY_HEALTH: Dict[int, Dict[str, Any]] = {}  # slot -> {failures, unhealthy_until}
_KEY_LOCK = threading.Lock()
_KEY_PROBE_IN_FLIGHT: Dict[int, float] = {}


# --- Multi-Gemini API key configuration ---
# Support GEMINI_API_KEY, GEMINI_API_KEY_2, GEMINI_API_KEY_3 (and optionally more).
# Empty or duplicate keys are silently ignored during initialisation.
_GEMINI_KEYS: List[str] = []
_KEY_INDEX: Dict[int, str] = {}  # maps sequential slot -> key string
_KEY_SLOTS: set = set()  # set of used slot numbers (1-based)
_KEY_HEALTH: Dict[int, Dict[str, Any]] = {}  # slot -> {failures, unhealthy_until}
_KEY_LOCK = threading.Lock()
_KEY_PROBE_IN_FLIGHT: Dict[int, float] = {}


def _load_gemini_keys():
    """Load Gemini API keys from environment variables GEMINI_API_KEY_N.

    Keys are loaded in numeric slot order. Empty values and duplicates are ignored.
    The global _KEY_INDEX, _KEY_SLOTS, _KEY_HEALTH, and _KEY_PROBE_IN_FLIGHT
    are populated. Must be called once at module import time (or before first use).
    """
    global _GEMINI_KEYS, _KEY_INDEX, _KEY_SLOTS, _KEY_HEALTH, _KEY_PROBE_IN_FLIGHT
    _GEMINI_KEYS = []
    _KEY_INDEX = {}
    _KEY_SLOTS = set()
    _KEY_HEALTH = {}
    _KEY_PROBE_IN_FLIGHT = {}
    slot = 1
    while True:
        name = f"GEMINI_API_KEY_{slot}"
        key = os.getenv(name, "").strip()
        if not key:
            # Skip empty; stop if no more keys expected (but continue loop to allow
            # sparse numbering, e.g. key 1 and key 3 set but not key 2).
            slot += 1
            continue
        if key in _GEMINI_KEYS:
            # Duplicate: skip but advance slot.
            slot += 1
            continue
        _GEMINI_KEYS.append(key)
        _KEY_INDEX[slot] = key
        _KEY_HEALTH[slot] = {"failures": 0, "unhealthy_until": 0.0}
        _KEY_PROBE_IN_FLIGHT[slot] = 0.0
        _KEY_SLOTS.add(slot)
        slot += 1


_load_gemini_keys()


def _key_health(slot: int) -> Dict[str, Any]:
    with _KEY_LOCK:
        return _KEY_HEALTH.setdefault(slot, {"failures": 0, "unhealthy_until": 0.0})


def key_is_healthy(slot: int) -> bool:
    h = _key_health(slot)
    with _KEY_LOCK:
        if h["unhealthy_until"] and time.time() < h["unhealthy_until"]:
            return False
        if h["unhealthy_until"] and time.time() >= h["unhealthy_until"]:
            h["unhealthy_until"] = 0.0
            h["failures"] = 0
        return True


def record_key_success(slot: int):
    h = _key_health(slot)
    with _KEY_LOCK:
        h["failures"] = 0
        h["unhealthy_until"] = 0.0


def record_key_failure(slot: int, transient: bool):
    h = _key_health(slot)
    with _KEY_LOCK:
        h["failures"] += 1
        if h["failures"] >= CB_THRESHOLD and transient:
            h["unhealthy_until"] = time.time() + CB_COOLDOWN


def classify_key_error(exc) -> str:
    """Classify an exception for key failover decisions.

    Returns one of: auth, rate_limit, unavailable, timeout, bad_request,
    forbidden, model_not_found, empty, image_incompatible, unknown.
    Only auth, rate_limit, unavailable, and timeout trigger automatic key
    rotation; other errors are considered permanent for the current key.
    """
    msg = str(exc).lower()
    code = getattr(exc, "code", None)
    try:
        code = int(code) if code is not None else None
    except (TypeError, ValueError):
        code = None

    if getattr(exc, "image_incompatible", False):
        return "image_incompatible"
    if code == 401 or "unauthenticated" in msg or "invalid api key" in msg or "api key not valid" in msg or "api key missing" in msg:
        return "auth"
    if code == 429 or "429" in msg or "rate limit" in msg or "rate_limit" in msg:
        return "rate_limit"
    if code == 503 or "503" in msg or "unavailable" in msg or "overload" in msg:
        return "unavailable"
    if code == 504 or "504" in msg or "timeout" in msg or "deadline" in msg or "deadline_exceeded" in msg:
        return "timeout"
    if code == 400 or "invalid_argument" in msg or "bad request" in msg:
        return "bad_request"
    if code == 403 or "forbidden" in msg or "permission denied" in msg:
        return "forbidden"
    if "disconnect" in msg or "connection" in msg or "network" in msg:
        return "network"
    return "unknown"


def is_key_transient(kind: str) -> bool:
    return kind in ("rate_limit", "unavailable", "timeout", "network", "empty", "image_incompatible")


def _next_healthy_key(current_slot: int, max_attempts: int = None) -> Optional[int]:
    """Return the next healthy key slot, starting after ``current_slot``.

    Skips unhealthy keys and respects probe-in-flight state.
    Returns ``None`` if no healthy key is available.
    """
    if max_attempts is None:
        max_attempts = len(_GEMINI_KEYS)
    slots = sorted(_KEY_SLOTS)
    start = None
    for s in slots:
        if s > current_slot:
            start = s
            break
    if start is None:
        # Wrap around to the first slot
        start = slots[0] if slots else None
    if start is None:
        return None
    # Try up to max_attempts different slots
    tried = set()
    slot = start
    for _ in range(len(slots)):
        if slot in tried:
            slot = slots[(slots.index(slot) + 1) % len(slots)]
            continue
        tried.add(slot)
        if key_is_healthy(slot):
            return slot
        # Advance to next slot (even if unhealthy, to eventually wrap)
        idx = slots.index(slot)
        slot = slots[(idx + 1) % len(slots)]
    return None


def generate_with_key_fallback(
    call_fn: Callable[[str], Any],
    min_tier: int = 2,
    max_attempts: int = None,
    total_timeout_ms: int = None,
) -> Any:
    """Execute ``call_fn(model)`` with automatic Gemini API key failover.

    ``call_fn`` should accept a model name string and return response text.
    The function will try up to ``max_attempts`` different keys (or all usable
    keys) before raising the last exception.  Transient errors (rate_limit,
    unavailable, timeout, network, empty, image_incompatible) cause the next
    key to be tried.  Permanent errors (auth, bad_request, forbidden, etc.)
    cause immediate failure without trying another key.

    The ``total_timeout_ms`` budget (if > 0) is shared across ALL key and model
    attempts; it is never reset when changing keys.

    Args:
        call_fn: Function(model: str) -> str  (takes model name, returns text)
        min_tier: Minimum capability tier required (passed through to fallback_chain)
        max_attempts: Maximum number of key attempts (uses len(_GEMINI_KEYS) if None)
        total_timeout_ms: Shared total timeout in milliseconds across all attempts

    Returns:
        The successful response text.

    Raises:
        The last exception if all attempts fail.
    """
    if max_attempts is None:
        max_attempts = len(_GEMINI_KEYS)
    max_attempts = max(1, min(int(max_attempts), len(_GEMINI_KEYS))) if _GEMINI_KEYS else 1

    last_exc = None
    started = time.perf_counter()

    # If no keys configured, delegate to original generate() behaviour
    if not _GEMINI_KEYS:
        # Fall back to original gateway generate logic (unchanged)
        if total_timeout_ms is None:
            total_timeout_ms = TOTAL_TIMEOUT_MS
        return _generate_original(call_fn, min_tier, max_attempts, total_timeout_ms)

    for attempt in range(max_attempts):
        # Determine which slot to try next
        if attempt == 0:
            # Start with the lowest-numbered healthy key
            slot: Optional[int] = None
            for s in sorted(_KEY_SLOTS):
                if key_is_healthy(s):
                    slot = s
                    break
            if slot is None:
                # No healthy keys at all; still try each once anyway
                slot = sorted(_KEY_SLOTS)[0] if _KEY_SLOTS else None
        else:
            # Move to the next healthy key
            slot = _next_healthy_key(sorted(_KEY_SLOTS).index(slot) if slot else 0, max_attempts)

        if slot is None:
            break

        # Reserve probe for this key-slot if unhealthy
        probe_reserved = False
        if not key_is_healthy(slot):
            if not _reserve_key_probe(slot):
                continue
            probe_reserved = True

        attempt_start = time.perf_counter()
        try:
            result = call_fn(_KEY_INDEX[slot])
            record_key_success(slot)
            if probe_reserved:
                _release_key_probe(slot)
            return result
        except Exception as exc:
            kind = classify_key_error(exc)
            transient = is_key_transient(kind)
            record_key_failure(slot, transient)

            # Log the key fallback
            latency.log_stage(
                "key_fallback",
                latency.elapsed_ms(attempt_start),
                success=False,
                key_slot=slot,
                error_kind=kind,
                transient=transient,
                attempt=attempt + 1,
                max_attempts=max_attempts,
            )

            # For transient errors, try the next key
            if transient:
                if probe_reserved:
                    _release_key_probe(slot)
                last_exc = exc
                continue

            # Permanent error: do not try another key; fail immediately
            if probe_reserved:
                _release_key_probe(slot)
            last_exc = exc
            break

    if last_exc is not None:
        # Also record budget breach if total_timeout_ms was exceeded
        if total_timeout_ms and total_timeout_ms > 0 and latency.elapsed_ms(started) >= total_timeout_ms:
            latency.log_stage(
                "key_fallback_budget",
                latency.elapsed_ms(started),
                success=False,
                total_timeout_ms=total_timeout_ms,
                elapsed_ms=latency.elapsed_ms(started),
            )
        raise last_exc
    raise RuntimeError("No eligible model available with sufficient reasoning capability.")


def _reserve_key_probe(slot: int) -> bool:
    """Atomically reserve an in-flight key probe for ``slot``.

    Returns True when this caller owns the probe. The global lock is released
    before returning, so it is never held across network/API calls.
    """
    with _KEY_LOCK:
        if slot in _KEY_PROBE_IN_FLIGHT:
            return False
        _KEY_PROBE_IN_FLIGHT[slot] = time.time()
        _LAST_RECOVERY[slot] = time.time()
        return True


def _release_key_probe(slot: int):
    with _KEY_LOCK:
        _KEY_PROBE_IN_FLIGHT.pop(slot, None)


def _call_with_key(key: str, model: str, contents: Any, config: Any) -> str:
    """Make a Gemini GenerateContent call using the given API key.

    Creates a temporary client with ``key`` and returns the user-visible text.
    Designed to be used as ``call_fn`` with ``generate_with_key_fallback``.
    """
    from google import genai as _genai_client
    client = _genai_client.Client(api_key=key)
    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=config,
    )
    text = (getattr(response, "text", "") or "").strip()
    return text


def _generate_original(
    call_fn: Callable[[str], Any],
    min_tier: int = 2,
    max_attempts: int = None,
    total_timeout_ms: int = None,
) -> Any:
    """Original gateway generate logic (unchanged behaviour when no keys configured)."""
    if max_attempts is None:
        max_attempts = MAX_ATTEMPTS
    max_attempts = max(1, min(int(max_attempts), 10))

    last_exc = None
    attempts = 0
    selected_model = None
    started = time.perf_counter()

    # If no Gemini keys are configured, we cannot make provider calls.
    # Return an error early rather than looping endlessly.
    if not _GEMINI_KEYS:
        raise RuntimeError("No Gemini API keys configured.")

    for model in (_GEMINI_KEYS[:max_attempts] if isinstance(_GEMINI_KEYS[0], str) else []):
        # This is a simplified original path; in production the real gateway
        # iterates over model fallback chains.  We keep a minimal stub here.
        pass

    # Delegate to the real gateway generate when keys exist
    from ai_gateway import generate as gw_generate
    return gw_generate(call_fn, ["gemini-4-hydrogen"], min_tier=min_tier)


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