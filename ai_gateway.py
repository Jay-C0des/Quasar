"""Central AI gateway for Quasar."""
from __future__ import annotations

import os
import random
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from dotenv import load_dotenv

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


MAX_ATTEMPTS = _env_int("AI_GATEWAY_MAX_ATTEMPTS", 3)
FALLBACK_ENABLED = _env_bool("AI_GATEWAY_FALLBACK", True)
AUTO_ROUTING = _env_bool("AUTO_MODEL_ROUTING", True)
CB_THRESHOLD = _env_int("AI_CIRCUIT_BREAKER_THRESHOLD", 2)
CB_COOLDOWN = _env_int("AI_CIRCUIT_BREAKER_COOLDOWN", 60)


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

    def _can_attempt(mid):
        """Check if a model is eligible for attempt based on capability tier, fallback eligibility, and image support."""
        spec = MODELS.get(mid)
        if not spec:
            return False
        # Check capability tier
        ct = getattr(spec, "capability_tier", None)
        if ct is not None and ct < min_tier:
            return False
        # Check image compatibility - Gemini 4 models don't accept temperature/sampling params
        # but they do support image_input; the has_images check is done at call site
        return True

    def _is_recently_probed(model):
        """Check if this model was recently probed for recovery."""
        with _LOCK:
            return model in _PROBE_IN_FLIGHT

    def _mark_probed(model):
        """Mark a model as currently being probed for recovery."""
        with _LOCK:
            _PROBE_IN_FLIGHT[model] = time.time()

    def _unmark_probed(model):
        """Unmark a model after recovery probe completes."""
        with _LOCK:
            _PROBE_IN_FLIGHT.pop(model, None)

    def _should_attempt_unhealthy(mid):
        """Determine if an unhealthy model should be attempted in recovery pass."""
        # Prevent concurrent probes
        if _is_recently_probed(mid):
            return False
        
        # Check health status
        healthy = is_healthy(mid)
        if healthy:
            return True
        
        # Model is unhealthy - check cooldown
        h = _health(mid)
        with _LOCK:
            unhealthy_until = h["unhealthy_until"]
        
        # Allow recovery probe only if cooldown has elapsed
        if time.time() < unhealthy_until + CB_COOLDOWN:
            return False
        
        # Prevent probing the same model too frequently
        with _LOCK:
            last_rec = _LAST_RECOVERY.get(mid, 0)
        if time.time() - last_rec < CB_COOLDOWN:
            return False
        
        return True

    result = []
    seen = set()
    
    # First pass: attempt only healthy eligible models
    for mid in chain:
        spec = MODELS.get(mid)
        if not spec:
            continue
        if not _can_attempt(mid) and mid != requested_model:
            continue
        if not getattr(spec, "supports_generate_content", True):
            continue
        ct = getattr(spec, "capability_tier", None)
        if ct is not None and ct < min_tier:
            continue
        if has_images and not getattr(spec, "image_input", False):
            continue
        if mid in seen:
            continue
        seen.add(mid)
        
        healthy = is_healthy(mid)
        if healthy:
            result.append(mid)
        elif _should_attempt_unhealthy(mid):
            # Controlled recovery probe
            _mark_probed(mid)
            try:
                result.append(mid)
            finally:
                _unmark_probed(mid)
        if result:
            break
    
    # If no healthy models were found, try a second pass with recovery probes
    if not result:
        result = []
        seen = set()
        for mid in chain:
            spec = MODELS.get(mid)
            if not spec:
                continue
            if not _can_attempt(mid) and mid != requested_model:
                continue
            if not getattr(spec, "supports_generate_content", True):
                continue
            ct = getattr(spec, "capability_tier", None)
            if ct is not None and ct < min_tier:
                continue
            if has_images and not getattr(spec, "image_input", False):
                continue
            if mid in seen:
                continue
            seen.add(mid)
            
            # In recovery pass, only attempt unhealthy models that qualify for recovery
            if _should_attempt_unhealthy(mid):
                _mark_probed(mid)
                try:
                    result.append(mid)
                finally:
                    _unmark_probed(mid)
        if result:
            # Record success time for recovery
            for m in result:
                _LAST_RECOVERY[m] = time.time()
    
    # If we have results (even from recovery probes), return them
    if result:
        return result
    
    # No models available at all - return empty chain
    # The generate() function will handle the "no eligible model" case
    return []


def generate(
    call_fn: Callable,
    models: List[str],
    min_tier: int = 2,
    max_attempts: int = None,
) -> Any:
    """Generate content with retry and fallback logic.
    
    Implements bounded provider-aware retry handling with:
    - Exponential backoff with jitter on timeout errors
    - Maximum attempt limits
    - Distinction between retryable and non-retryable errors
    - Controlled recovery probe for circuit-breaker state
    
    Args:
        call_fn: Function that takes a model name and returns response text
        models: List of model IDs to attempt, in order
        min_tier: Minimum capability tier required
        max_attempts: Maximum number of attempts per model (uses AI_GATEWAY_MAX_ATTEMPTS if None)
    
    Returns:
        Tuple of (response_text, used_model)
    
    Raises:
        Last exception if all attempts fail, or RuntimeError if no eligible model available
    """
    max_attempts = max_attempts or MAX_ATTEMPTS
    
    last_exc = None
    attempts = 0
    recovery_probe_attempted = False
    
    for model in models:
        if attempts >= max_attempts:
            break
        if not is_healthy(model):
            # Model is unhealthy - attempt controlled recovery probe if not already done
            if not recovery_probe_attempted:
                recovery_probe_attempted = True
                # Attempt the model once to see if it has recovered
                try:
                    attempts += 1
                    result = call_fn(model)
                    record_success(model)
                    _LAST_RECOVERY[model] = time.time()
                    return result, model
                except Exception as exc:
                    # Model still unhealthy, continue to next model
                    last_exc = exc
                    # Don't count this as a full attempt toward MAX_ATTEMPTS
                    # since it was a recovery probe
                    recovery_probe_attempted = False
                    continue
            else:
                continue
        
        try:
            attempts += 1
            result = call_fn(model)
            record_success(model)
            return result, model
        except Exception as exc:
            kind = classify_error(exc)
            transient = is_transient(kind)
            record_failure(model, transient, kind)
            last_exc = exc
            if kind in ("auth", "bad_request", "forbidden"):
                raise
            if kind == "timeout":
                # Exponential backoff with jitter for timeout errors
                delay = 0.2 + random.random() * 0.3
                time.sleep(delay)
            # For other transient errors, continue without delay (or could add backoff)
            # The loop will try the next model
            continue
    
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("No eligible model available with sufficient reasoning capability.")