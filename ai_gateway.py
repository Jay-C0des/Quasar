"""Central AI gateway for Quasar.

Wraps the Gemini provider with adaptive routing, bounded retries, automatic
fallback and a lightweight in-memory circuit breaker. All generation entry
points should call ``generate()`` here instead of the SDK directly.
"""
from __future__ import annotations

import os
import random
import time
from typing import Any, Callable, Dict, List, Optional

from dotenv import load_dotenv

load_dotenv()

MAX_ATTEMPTS = int(os.getenv("AI_GATEWAY_MAX_ATTEMPTS", "3"))
FALLBACK_ENABLED = os.getenv("AI_GATEWAY_FALLBACK", "true").lower() in ("1", "true", "yes")
AUTO_ROUTING = os.getenv("AUTO_MODEL_ROUTING", "true").lower() in ("1", "true", "yes")
CB_THRESHOLD = int(os.getenv("AI_CIRCUIT_BREAKER_THRESHOLD", "2"))
CB_COOLDOWN = int(os.getenv("AI_CIRCUIT_BREAKER_COOLDOWN", "60"))

# In-memory health state: model -> {"failures": int, "unhealthy_until": float}
_HEALTH: Dict[str, Dict[str, Any]] = {}


def _health(model: str) -> Dict[str, Any]:
    return _HEALTH.setdefault(model, {"failures": 0, "unhealthy_until": 0.0})


def is_healthy(model: str) -> bool:
    h = _health(model)
    if h["unhealthy_until"] and time.time() < h["unhealthy_until"]:
        return False
    if h["unhealthy_until"] and time.time() >= h["unhealthy_until"]:
        h["unhealthy_until"] = 0.0
        h["failures"] = 0
    return True


def record_success(model: str) -> None:
    h = _health(model)
    h["failures"] = 0
    h["unhealthy_until"] = 0.0


def record_failure(model: str, transient: bool) -> None:
    if not transient:
        return
    h = _health(model)
    h["failures"] += 1
    if h["failures"] >= CB_THRESHOLD:
        h["unhealthy_until"] = time.time() + CB_COOLDOWN


def classify_error(exc: Exception) -> str:
    msg = str(exc).lower()
    code = getattr(exc, "code", None)
    try:
        code = int(code) if code is not None else None
    except (TypeError, ValueError):
        code = None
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
    # network-ish
    if "disconnect" in msg or "connection" in msg or "network" in msg:
        return "network"
    return "unknown"


def is_transient(kind: str) -> bool:
    return kind in ("rate_limit", "unavailable", "timeout", "network", "empty")


def classify_complexity(message: str, history=None) -> int:
    """Return minimum capability tier (1/2/3) for a request."""
    text = (message or "").lower()
    history = history or []
    # follow-up awareness: inherit depth from history cues
    followup_boost = 0
    if len(text.split()) <= 8 and any(c in text for c in ("it", "that", "this", "derive", "detail")):
        followup_boost = 1
    # advanced keywords
    advanced = ["derive", "derivation", "prove", "calculate", "compute", "multi-step",
                "schrodinger", "schrödinger", "wavelength", "numerical", "equation"]
    balanced = ["explain", "compare", "why", "how", "concept", "effect", "difference"]
    if any(k in text for k in advanced):
        tier = 3
    elif any(k in text for k in balanced):
        tier = 2
    else:
        # length heuristic
        if len(text.split()) > 40:
            tier = 2
        else:
            tier = 1
    # math expressions
    import re
    if re.search(r"\d", text) and ("=" in text or "calculate" in text or "at " in text):
        tier = max(tier, 3) if "calculate" in text else max(tier, 2)
    if followup_boost and tier < 3:
        tier += 0  # placeholder; history handled below
    # follow-up: "explain in detail" / "now derive" -> boost
    if "in detail" in text or "in more detail" in text or "detailed" in text:
        tier = max(tier, 2)
    if "derive" in text or "now derive" in text:
        tier = 3
    # history inheritance: if previous user turn was complex, keep at least tier2
    if history:
        last_user = ""
        for h in reversed(history):
            if h.get("role") == "user":
                last_user = (h.get("text") or "").lower()
                break
        if any(k in last_user for k in advanced):
            tier = max(tier, 2)
    return max(1, min(3, tier))


def fallback_chain(min_tier: int, has_images: bool = False) -> List[str]:
    """Return candidate model ids meeting min_tier, in fallback order."""
    from model_registry import MODELS, UI_ORDER, supports_images
    # preferred primary by tier
    tier_models = {
        1: ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"],
        2: ["gemini-3.8-flash", "gemini-4-hydrogen", "gemini-3.6-flash", "gemini-3.5-flash-lite"],
        3: ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash"],
    }
    chain = tier_models.get(min_tier, tier_models[2])
    # filter by capability tier metadata if present
    result = []
    for mid in chain:
        spec = MODELS.get(mid)
        if not spec:
            continue
        ct = getattr(spec, "capability_tier", None)
        if ct is not None and ct < min_tier:
            continue
        if has_images and not supports_images(mid):
            continue
        if not is_healthy(mid):
            continue
        result.append(mid)
    # de-dup
    seen = set()
    out = []
    for m in result:
        if m not in seen:
            seen.add(m)
            out.append(m)
    return out


def generate(call_fn: Callable[[str], Any], models: List[str], min_tier: int = 2) -> Any:
    """Try models in order; return first successful result. Raises last error if none."""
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
            # empty response handling: treat as transient
            if getattr(exc, "empty_response", False):
                kind = "empty"
            transient = is_transient(kind)
            record_failure(model, transient)
            last_exc = exc
            if kind in ("auth", "bad_request", "forbidden"):
                # don't rotate blindly; but forbidden may skip if others exist
                if kind == "forbidden":
                    continue
                raise
            # bounded retry with backoff for timeout
            if kind == "timeout":
                time.sleep(0.2 + random.random() * 0.3)
            continue
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("No eligible model available with sufficient reasoning capability.")
PYEOF
echo done