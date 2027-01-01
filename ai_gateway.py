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


MAX_ATTEMPTS = _env_int("AI_GATEWAY_MAX_ATTEMPTS", 3)
FALLBACK_ENABLED = _env_bool("AI_GATEWAY_FALLBACK", True)
AUTO_ROUTING = _env_bool("AUTO_MODEL_ROUTING", True)
CB_THRESHOLD = _env_int("AI_CIRCUIT_BREAKER_THRESHOLD", 2)
CB_COOLDOWN = _env_int("AI_CIRCUIT_BREAKER_COOLDOWN", 60)

_LOCK = threading.Lock()
_HEALTH: Dict[str, Dict[str, Any]] = {}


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
    from model_registry import MODELS, supports_images

    tier_models = {
        1: ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"],
        2: ["gemini-3.8-flash", "gemini-4-hydrogen", "gemini-3.6-flash"],
        3: ["gemini-4-hydrogen", "gemini-3.8-flash"],
    }
    chain = list(tier_models.get(min_tier, tier_models[2]))
    if requested_model:
        chain = [requested_model] + [m for m in chain if m != requested_model]

    result = []
    seen = set()
    for pass_health in (True, False):
        result = []
        seen = set()
        for mid in chain:
            spec = MODELS.get(mid)
            if not spec:
                continue
            if not getattr(spec, "fallback_eligible", True) and mid != requested_model:
                continue
            if not getattr(spec, "supports_generate_content", True):
                continue
            ct = getattr(spec, "capability_tier", None)
            if ct is not None and ct < min_tier:
                continue
            if has_images and not supports_images(mid):
                continue
            if pass_health and not is_healthy(mid):
                continue
            if mid in seen:
                continue
            seen.add(mid)
            result.append(mid)
        if result:
            break
    return result


def generate(call_fn, models, min_tier=2):
    last_exc = None
    attempts = 0
    for model in models:
        if attempts >= MAX_ATTEMPTS:
            break
        if not is_healthy(model):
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
                time.sleep(0.2 + random.random() * 0.3)
            continue
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("No eligible model available with sufficient reasoning capability.")