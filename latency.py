"""Request-scoped latency instrumentation for Quasar.

The helpers in this module are intentionally lightweight and side-effect free:
they only use ``time.perf_counter()`` and write one structured log line per
stage.  They never inspect prompts, attachments, API keys or other user data;
callers pass only whitelisted scalar metadata (model ids, counts, booleans,
error kinds).

A trace is bound to the current context with ``contextvars`` so Flask request
handlers, retrieval, routing and generation share the same request id and
endpoint without threading arguments through every function.
"""

from __future__ import annotations

import contextvars
import re
import time
from typing import Any, Optional


class LatencyTrace:
    """Small metadata holder for one request."""

    __slots__ = ("request_id", "endpoint")

    def __init__(self, request_id: Optional[str] = None, endpoint: Optional[str] = None):
        self.request_id = request_id or "internal"
        self.endpoint = endpoint or "internal"


_current_trace: contextvars.ContextVar[Optional[LatencyTrace]] = contextvars.ContextVar(
    "quasar_latency_trace", default=None
)


def start_trace(request_id: Optional[str] = None, endpoint: Optional[str] = None) -> LatencyTrace:
    """Bind a new trace to the current execution context."""
    trace = LatencyTrace(request_id=request_id, endpoint=endpoint)
    _current_trace.set(trace)
    return trace


def current_trace() -> Optional[LatencyTrace]:
    return _current_trace.get()


def clear_trace() -> None:
    _current_trace.set(None)


def elapsed_ms(start: float) -> float:
    """Elapsed milliseconds since a ``time.perf_counter()`` timestamp."""
    return (time.perf_counter() - start) * 1000.0


_SAFE_KEY_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]*$")
_UNSAFE_VALUE_RE = re.compile(r"[\s\r\n\t]+")


def _safe_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.3f}"
    if isinstance(value, (int, list, tuple)):
        if isinstance(value, (list, tuple)):
            return ",".join(_safe_scalar(v) for v in value[:8])
        return str(value)
    text = _UNSAFE_VALUE_RE.sub("_", str(value))
    # Keep log lines bounded and free-form metadata out of the log format.
    return text[:80]


def log_stage(
    stage: str,
    duration_ms: float,
    success: bool = True,
    model: Optional[str] = None,
    **fields: Any,
) -> None:
    """Emit one structured latency line with request id/endpoint context."""
    trace = _current_trace.get()
    request_id = trace.request_id if trace else "internal"
    endpoint = trace.endpoint if trace else "internal"

    parts = [
        "[latency]",
        f"request_id={_safe_scalar(request_id)}",
        f"endpoint={_safe_scalar(endpoint)}",
        f"stage={_safe_scalar(stage)}",
        f"duration_ms={max(0.0, float(duration_ms)):.2f}",
        f"success={'true' if success else 'false'}",
    ]
    if model is not None:
        parts.append(f"model={_safe_scalar(model)}")
    for key in sorted(fields):
        if not _SAFE_KEY_RE.match(str(key)):
            continue
        value = fields[key]
        if value is None:
            continue
        parts.append(f"{key}={_safe_scalar(value)}")
    print(" ".join(parts), flush=True)


class timed:
    """Context manager measuring one stage with ``time.perf_counter()``."""

    def __init__(self, stage: str, model: Optional[str] = None, **fields: Any):
        self.stage = stage
        self.model = model
        self.fields = fields
        self.start = 0.0
        self.success = True

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def fail(self, **extra: Any) -> None:
        """Mark the stage as failed and add safe metadata."""
        self.success = False
        self.fields.update(extra)

    def __exit__(self, exc_type, exc, tb):
        fields = dict(self.fields)
        if exc is not None:
            self.success = False
            fields.setdefault("error_type", type(exc).__name__)
        log_stage(
            self.stage,
            elapsed_ms(self.start),
            success=self.success,
            model=self.model,
            **fields,
        )
        return False
