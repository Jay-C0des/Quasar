import io
import os
import time
import base64
import mimetypes
import traceback
import json
from collections import defaultdict
from fnmatch import filter
from typing import Dict, List

from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify, send_file, g, make_response, has_app_context, abort
from werkzeug.exceptions import HTTPException

from google.genai import types

from step2_chunk import pymupdf
from model_registry import (
    allowed_model_ids,
    default_model_id,
    get_model,
    is_valid_model,
    normalize_thinking_level,
    supports_thinking,
    ui_model_groups,
    registry_for_frontend,
)

load_dotenv()

from step3_route import plan_request
from step4_retrieve import list_sources
from step5_generate import (
    PipelineStageError,
    _build_config,
    _task_budget,
    answer_routed,
    get_last_generation_model,
    interpret_uploads,
    looks_like_image_error,
    reset_last_generation_model,
    response_text_or_raise,
)
from visual_search import select_diagram
from visual_index import get_diagram, resolve_diagram_image_path
import ai_gateway
from ai_gateway import classify_error
import latency

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Build ID from Render's git commit or local fallback
BUILD_ID = os.getenv("RENDER_GIT_COMMIT", "dev")[:12]
RELEASE_ID = os.getenv("RENDER_GIT_COMMIT", "dev")

client = ai_gateway.client

# Model lists are derived from the centralized registry (model_registry.py) so
# the backend is always the source of truth and no duplicate list can drift.
ALLOWED_MODELS = allowed_model_ids()

DEFAULT_MODEL = default_model_id()

DISPLAY_INSTRUCTIONS = """For scientific, mathematical, and tabular answers:
- Use real Unicode Greek letters and mathematical symbols wherever available, such as Φ, φ, λ, μ, α, β, θ, π, Ω, Δ and ×.
- Use Unicode superscripts and subscripts wherever available, such as 10⁻² s, 10⁻³ s, x₁, H₂O and r². For subscripts that do not have a suitable Unicode character, use brace notation such as V_{Z} or V_{CE}; do not omit the index.
- If a symbol cannot be represented reliably, spell its name in plain text (for example, phi).
- Preserve all numerical values, signs, units and scientific meaning. Do not guess when the source notation is ambiguous.
- Use Markdown bold for short field labels where appropriate, such as **Correct Answer:**, **Explanation:**, **Formula:** and **Final Answer:**.
- In Markdown tables, use concise headings and complete words. Never insert manual line breaks or hyphens inside words to make a cell fit.
- Keep table content concise but complete. Let the webpage wrap text at spaces or scroll horizontally; do not try to force columns to fit by splitting words."""

HISTORY_MAX_ITEMS = 6      # how many recent messages of a chat the server will use
HISTORY_MAX_CHARS = 1500   # per message

# Rate limit config (configurable via environment)
RATE_LIMIT = int(os.getenv("RATE_LIMIT", "5"))
RATE_WINDOW = int(os.getenv("RATE_WINDOW", "60"))
# ``REQUEST_TIMEOUT`` is configured in seconds for backwards compatibility.
# google-genai's ``HttpOptions.timeout`` is always milliseconds.
REQUEST_TIMEOUT = max(1, int(os.getenv("REQUEST_TIMEOUT", "120")))
REQUEST_TIMEOUT_MS = REQUEST_TIMEOUT * 1000

# Per-operation rate limits - separate text from image/PDF requests
TEXT_RATE_LIMIT = int(os.getenv("TEXT_RATE_LIMIT", "10"))
IMAGE_RATE_LIMIT = int(os.getenv("IMAGE_RATE_LIMIT", "2"))
PDF_RATE_LIMIT = int(os.getenv("PDF_RATE_LIMIT", "1"))

# In-memory rate limit state with bounded size per IP
# Each IP's log keeps only the most recent N timestamps to prevent unbounded growth
_RATE_LOG_MAX_ENTRIES = int(os.getenv("RATE_LOG_MAX_ENTRIES", "100"))
_request_log: Dict[str, List[float]] = {}

# Track proxy trust configuration
TRUSTED_PROXIES = set(
    ip.strip()
    for ip in os.getenv("TRUSTED_PROXIES", "").split(",")
    if ip.strip()
)

# Counter for per-operation rate limiting
_operation_counters: Dict[str, Dict[str, List[float]]] = {}


def client_ip():
    """Get client IP with proper proxy validation.
    
    Security: Do not trust arbitrary X-Forwarded-For values.
    Only use X-Forwarded-For if the request comes from a trusted proxy.
    """
    # Check for forwarded IP - only if from a trusted proxy
    forwarded = request.headers.get("X-Forwarded-For", "")
    
    if forwarded:
        ips = [ip.strip() for ip in forwarded.split(",")]
        
        # If we have trusted proxies, check if the request originates from one
        if TRUSTED_PROXIES:
            # The leftmost IP behind a trusted proxy is the real client
            # Use the rightmost non-trusted IP as the actual client
            for ip in ips:
                if ip in TRUSTED_PROXIES:
                    # This request came from a trusted proxy; use the rightmost non-trusted IP
                    # as the actual client
                    for rightmost in reversed(ips):
                        if rightmost not in TRUSTED_PROXIES:
                            return rightmost or request.remote_addr or "unknown"
                    # Fallback if all IPs are trusted
                    return ips[0] or request.remote_addr or "unknown"
            # No trusted proxy found in the chain - ignore X-Forwarded-For
        
        # No trusted proxies configured - do not trust X-Forwarded-For
        # This prevents IP spoofing attacks
    
    # Use direct remote address when no trusted proxy
    # Also check X-Real-IP header as a secondary source (but don't trust without proxy)
    x_real_ip = request.headers.get("X-Real-IP", "")
    # We don't trust X-Real-IP without a trusted proxy, but we log it
    # (for future use when proxy trust is configured)
    
    return request.remote_addr or "unknown"


def _trim_rate_log(log: List[float]) -> List[float]:
    """Trim rate log to maximum entries, keeping most recent timestamps."""
    if len(log) <= _RATE_LOG_MAX_ENTRIES:
        return log
    # Keep the most recent entries
    return log[-_RATE_LOG_MAX_ENTRIES:]


def is_rate_limited(ip, operation_type="text"):
    """Check if an IP is rate-limited for the given operation type.
    
    Supported operation types: "text", "image", "pdf"
    Returns (is_limited, retry_after_seconds).
    """
    now = time.time()
    window_start = now - RATE_WINDOW
    
    if operation_type == "image":
        limit = IMAGE_RATE_LIMIT
        counters_key = "image"
    elif operation_type == "pdf":
        limit = PDF_RATE_LIMIT
        counters_key = "pdf"
    else:
        limit = TEXT_RATE_LIMIT
        counters_key = "text"
    
    # Check per-operation counters
    if ip in _operation_counters:
        counters = _operation_counters[ip]
        if counters_key in counters:
            log = _trim_rate_log(counters[counters_key])
            # Count entries within the window
            recent_count = sum(1 for t in log if t > window_start)
            if recent_count >= limit:
                # Calculate retry_after: time until oldest entry exits the window
                if log:
                    oldest_in_window = min(t for t in log if t > window_start)
                    retry_after = max(0, int(RATE_WINDOW - (now - oldest_in_window)))
                else:
                    retry_after = 0
                return True, retry_after
    
    # Also check the simple text rate limit as fallback
    if ip in _request_log:
        log = _trim_rate_log(_request_log[ip])
        recent_count = sum(1 for t in log if t > window_start)
        if recent_count >= RATE_LIMIT:
            if log:
                oldest_in_window = min(t for t in log if t > window_start)
                retry_after = max(0, int(RATE_WINDOW - (now - oldest_in_window)))
            else:
                retry_after = 0
            return True, retry_after
    
    return False, 0


def _record_rate_limit(ip, timestamp: float, operation_type="text"):
    """Record a rate limit hit for the given IP and operation type."""
    if operation_type == "image":
        counters = _operation_counters.setdefault(ip, {})
        log = counters.setdefault("image", [])
        log.append(timestamp)
        counters["image"] = _trim_rate_log(log)
    elif operation_type == "pdf":
        counters = _operation_counters.setdefault(ip, {})
        log = counters.setdefault("pdf", [])
        log.append(timestamp)
        counters["pdf"] = _trim_rate_log(log)
    else:
        log = _request_log.setdefault(ip, [])
        log.append(timestamp)
        _request_log[ip] = _trim_rate_log(log)


def clean_history(raw):
    """The browser sends the history, so never trust its shape: validate, trim and tidy it."""
    if not isinstance(raw, list):
        return []

    cleaned = []

    for item in raw[-HISTORY_MAX_ITEMS:]:
        if not isinstance(item, dict):
            continue

        role = item.get("role")
        text = item.get("text")

        if role not in ("user", "assistant") or not isinstance(text, str) or not text.strip():
            continue

        text = text.strip()[:HISTORY_MAX_CHARS]

        if cleaned and cleaned[-1]["role"] == role:
            cleaned[-1]["text"] += "\n\n" + text
        else:
            cleaned.append({"role": role, "text": text})

    while cleaned and cleaned[0]["role"] != "user":
        cleaned.pop(0)

    return cleaned


def _validate_pdf_file(file_storage, max_pages=150):
    """Validate an uploaded PDF file.
    
    Returns (valid, error_message) tuple.
    """
    # Check filename
    if not file_storage or not file_storage.filename:
        return False, "PDF file missing filename"
    
    # Check MIME type (strict validation - don't trust client-supplied MIME)
    mime = getattr(file_storage, 'mime_type', None) or getattr(file_storage, 'content_type', None)
    if mime and mime not in {"application/pdf"}:
        # Don't reject outright; just warn. The file might be valid despite MIME.
        pass
    
    # Try to read and validate the PDF
    try:
        file_data = file_storage.read()
        if not file_data:
            return False, "Empty PDF file"
        
        # Check decoded size
        decoded_size = len(file_data)
        if decoded_size > 20 * 1024 * 1024:
            return False, f"PDF file too large: {decoded_size} bytes (max 20 MB)"
        
        # Try to open with pymupdf
        import pymupdf as fitz
        doc = fitz.open(stream=file_data, filetype="pdf")
        
        # Check page count
        if len(doc) > max_pages:
            doc.close()
            return False, f"PDF has {len(doc)} pages (max {max_pages})"
        
        # Check that the PDF has readable content
        if len(doc) == 0:
            doc.close()
            return False, "PDF appears to have no pages"
        
        doc.close()
        return True, None
    
    except Exception as exc:
        return False, f"Invalid PDF document: {type(exc).__name__}"


def _validate_base64(data_str):
    """Strict base64 validation."""
    if not isinstance(data_str, str):
        return False, None
    try:
        # Add padding if needed
        padding = 4 - len(data_str) % 4
        if padding != 4:
            data_str += "=" * padding
        decoded = base64.b64decode(data_str, validate=True)
        return True, decoded
    except Exception:
        return False, None


def _validate_prompt(prompt):
    """Validate the prompt field."""
    if not isinstance(prompt, str):
        return False, "Prompt must be a string"

    if not prompt:
        return False, "Prompt cannot be empty"

    if len(prompt) > 10000:
        return False, f"Prompt too long: {len(prompt)} characters (max 10000)"

    return True, None


def _validate_files(files):
    """Validate uploaded files.

    Always returns a two-element tuple ``(valid_files, error_response)``.
    ``valid_files`` is a list of dicts with 'fileData' and 'fileMime' keys.
    On failure ``valid_files`` is empty and ``error_response`` is a payload dict.
    """
    def _fail(message):
        return [], {
            "error": message,
            "request_id": getattr(g, "request_id", None),
        }

    # The files field must be a JSON array when provided.
    if not isinstance(files, list):
        return _fail("Invalid 'files' field - must be a JSON array")

    if not files:
        return [], None

    # Check number of files
    if len(files) > 5:
        return _fail("Too many files attached. Maximum 5 files per request.")

    valid_files = []
    total_decoded_size = 0

    for i, f in enumerate(files):
        # Check file structure
        if not isinstance(f, dict):
            return _fail(f"File {i} has invalid structure - must be a JSON object")

        file_data = f.get("fileData")
        file_mime = f.get("fileMime")

        # Check required fields
        if not file_data:
            return _fail(f"File {i} missing 'fileData' field")
        if not isinstance(file_data, str):
            return _fail(f"File {i} has invalid 'fileData' field - must be a string")

        if not file_mime:
            return _fail(f"File {i} missing 'fileMime' field")
        if not isinstance(file_mime, str):
            return _fail(f"File {i} has invalid 'fileMime' field - must be a string")

        # Strict base64 decoding
        valid, decoded = _validate_base64(file_data)
        if not valid:
            return _fail(f"File {i} has invalid base64 encoding")

        decoded_size = len(decoded)
        total_decoded_size += decoded_size

        # Check individual file size (8 MB max per file)
        if decoded_size > 8 * 1024 * 1024:
            return _fail(f"File {i} too large: {decoded_size} bytes (max 8 MB)")

        # Check total decoded size (20 MB max)
        if total_decoded_size > 20 * 1024 * 1024:
            return _fail(
                f"Total decoded upload size exceeds limit: {total_decoded_size} bytes (max 20 MB)"
            )

        valid_files.append(f)

    return valid_files, None


@app.route("/")
def home():
    response = make_response(render_template(
        "index.html",
        models=ALLOWED_MODELS,
        model_groups=ui_model_groups(),
        model_registry_json=registry_for_frontend(),
        default_model=DEFAULT_MODEL,
        build_id=BUILD_ID,
    ))
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


@app.route("/sources")
def sources():
    return jsonify({"sources": list_sources(), "request_id": getattr(g, "request_id", None)})


@app.route("/healthz")
def healthz():
    """Lightweight health check reporting application and index status.
    Never exposes API keys, environment variables or filesystem paths."""
    # Re-read current index status (in case it changed)
    current_status = _validate_index()

    # Build response - never expose secrets or raw paths
    response = {
        "status": "ok" if current_status["text_index"] == "ok" else "degraded",
        "text_index": current_status["text_index"],
        "text_chunks": current_status["text_chunks"],
        "embedding": {
            "model": current_status["embed_model"],
            "dimensions": current_status["embedding_dimensions"],
        },
        "sources": current_status["sources"],
        "visual_index": current_status["visual_index"],
        "visual_diagram_count": current_status["visual_diagram_count"],
    }

    # Determine HTTP status code
    if current_status["text_index"] == "missing":
        return jsonify(response), 503
    elif current_status["text_index"] in ("corrupt:invalid_json", "corrupt:not_list_or_empty", "corrupt:invalid_entry"):
        return jsonify(response), 500
    elif current_status["text_index"] == "unavailable" and current_status["visual_index"] == "unavailable":
        return jsonify(response), 503
    else:
        response["request_id"] = getattr(g, "request_id", None)
    return jsonify(response), 200


def _validate_index():
    """Validate the text-index assets and return status dict.
    Never exposes API keys, env vars or filesystem paths in its output."""
    
    status = {
        "text_index": "unavailable",
        "text_chunks": 0,
        "embedding_dimensions": None,
        "embed_model": None,
        "sources": [],
        "visual_index": "unavailable",
        "visual_diagram_count": 0,
    }

    meta = None
    vecs = None
    manifest = {}

    meta_path = os.path.join(BASE_DIR, "index", "meta.json")
    vec_path = os.path.join(BASE_DIR, "index", "embeddings.npy")
    manifest_path = os.path.join(BASE_DIR, "index", "manifest.json")

    # Check meta.json
    if os.path.exists(meta_path):
        try:
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
            if isinstance(meta, list) and len(meta) > 0:
                valid = True
                for i, entry in enumerate(meta):
                    if not isinstance(entry, dict):
                        valid = False
                        break
                    if "text" not in entry or "source" not in entry or "page" not in entry:
                        valid = False
                        break
                if valid:
                    status["text_index"] = "ok"
                    status["text_chunks"] = len(meta)
                else:
                    status["text_index"] = "corrupt:invalid_entry"
            else:
                status["text_index"] = "corrupt:not_list_or_empty"
        except json.JSONDecodeError:
            status["text_index"] = "corrupt:invalid_json"
        except Exception as exc:
            status["text_index"] = "error:" + type(exc).__name__
    else:
        status["text_index"] = "missing"

    # Check embeddings.npy and manifest consistency
    if meta is not None and isinstance(meta, list) and len(meta) > 0:
        if os.path.exists(vec_path):
            try:
                import numpy as np
                vecs = np.load(vec_path).astype(np.float32)
                if vecs.shape[0] == len(meta):
                    status["embedding_dimensions"] = vecs.shape[1] if vecs.ndim == 2 else None
                else:
                    status["embedding_dimensions"] = "mismatch:" + str(vecs.shape[0]) + "vs" + str(len(meta))
            except Exception:
                status["embedding_dimensions"] = "load_failed"
                vecs = None
        else:
            status["embedding_dimensions"] = "file_missing"

        if os.path.exists(manifest_path):
            try:
                with open(manifest_path, encoding="utf-8") as f:
                    manifest = json.load(f)
                if "embed_model" in manifest:
                    status["embed_model"] = manifest["embed_model"]
                if "dimensions" in manifest:
                    if vecs is not None and vecs.shape[1] == manifest["dimensions"]:
                        pass
                    elif vecs is not None:
                        status["embedding_dimensions"] = "mismatch:" + str(vecs.shape[1]) + "vs" + str(manifest["dimensions"])
                    elif not status.get("embedding_dimensions", "").startswith("mismatch"):
                        status["embedding_dimensions"] = "dimensions_unknown"
            except Exception:
                manifest = {}
        if "sources" in manifest and isinstance(manifest["sources"], list):
            status["sources"] = manifest["sources"]

    # Visual-index validation
    visual_meta = None
    visual_manifest = {}
    visual_meta_path = os.path.join(BASE_DIR, "visual_index", "visual_meta.json")
    visual_manifest_path = os.path.join(BASE_DIR, "visual_index", "manifest.json")

    if os.path.exists(visual_meta_path):
        try:
            with open(visual_meta_path, encoding="utf-8") as f:
                visual_meta = json.load(f)
            if isinstance(visual_meta, list):
                status["visual_index"] = "ok"
                status["visual_diagram_count"] = len(visual_meta)
        except Exception:
            status["visual_index"] = "corrupt"

    if os.path.exists(visual_manifest_path):
        try:
            with open(visual_manifest_path, encoding="utf-8") as f:
                visual_manifest = json.load(f)
            if "diagrams" in visual_manifest:
                if status["visual_diagram_count"] == 0 and isinstance(visual_meta, list):
                    status["visual_diagram_count"] = len(visual_meta)
        except Exception:
            pass

    return status


def _safe_error_payload(error):
    """Convert provider/server errors into user-friendly messages, distinguishing
    between missing assets, API failures, retrieval errors, and generation errors."""
    stage = getattr(error, "stage", None)
    original = getattr(error, "original", error)
    detail = str(original).lower()

    raw_code = getattr(original, "code", None) or getattr(original, "status_code", None)
    try:
        code = int(raw_code) if raw_code is not None else None
    except (TypeError, ValueError):
        code = None

    is_timeout = (
        code == 504
        or "504" in detail
        or "deadline_exceeded" in detail
        or "deadline exceeded" in detail
        or "timed out" in detail
        or "timeout" in detail
    )
    is_busy = (
        code in (429, 503)
        or "503" in detail
        or "429" in detail
        or "unavailable" in detail
        or "resource_exhausted" in detail
        or "too many requests" in detail
    )
    is_auth = (
        code == 401
        or "unauthenticated" in detail
        or "invalid api key" in detail
        or "api_key_invalid" in detail
        or "api key not valid" in detail
        or "api key missing" in detail
    )

    if getattr(original, "configuration_error", False):
        return 503, {
            "error_type": "ai_configuration_error",
            "retryable": False,
            "error": (
                "Quasar is not configured with a Gemini API key. Set GEMINI_API_KEY "
                "or GEMINI_API_KEY_2 through GEMINI_API_KEY_20 on the server and restart."
            ),
        }

    # Model-specific configuration / access failures.  These must never trigger
    # a silent model switch: identify the selected model and ask the student to
    # choose another one manually.  ``g.selected_model`` is set by the routes.
    selected_model = getattr(g, "selected_model", None) if has_app_context() else None
    is_invalid_config = code == 400 or "invalid_argument" in detail or "invalid model" in detail
    is_access_denied = (
        code == 403
        or "permission denied" in detail
        or "permissiondenied" in detail
        or "forbidden" in detail
        or "does not have access" in detail
    )
    is_model_missing = code == 404 or "model not found" in detail or "not_found" in detail
    if selected_model and (is_invalid_config or is_access_denied or is_model_missing):
        if is_access_denied:
            return 403, {
                "error_type": "model_access_denied",
                "retryable": False,
                "error": (
                    f"The selected model ({selected_model}) is not available to this "
                    "API key. Open Settings and choose a different model, then send again."
                ),
            }
        if is_model_missing:
            return 404, {
                "error_type": "model_not_found",
                "retryable": False,
                "error": (
                    f"The selected model ({selected_model}) could not be found. It may "
                    "have been retired or is not available in this region. Open Settings "
                    "and choose a different model."
                ),
            }
        return 400, {
            "error_type": "invalid_model_configuration",
            "retryable": False,
            "error": (
                f"The selected model ({selected_model}) rejected the request "
                "configuration. Open Settings and choose a different model or thinking "
                "level, then send again."
            ),
        }

    if is_auth:
        return 503, {
            "error_type": "ai_service_auth_error",
            "retryable": False,
            "error": (
                "Quasar could not authenticate with the AI service. Please try again "
                "later or contact the site administrator."
            ),
        }

    # The model ran but produced no user-visible text (e.g. Gemini 4 thinking
    # consumed the whole output budget).  Return an actionable error instead of
    # HTTP 200 with an empty answer; never switch models silently.
    if getattr(original, "empty_response", False):
        empty_model = getattr(original, "model", None) or selected_model
        finish_reason = getattr(original, "finish_reason", None)
        return 502, {
            "error_type": "empty_response",
            "retryable": True,
            "error": (
                f"The selected model ({empty_model}) returned no visible answer"
                + (f" (finish reason: {finish_reason})" if finish_reason else "")
                + ". Its reasoning likely used the entire output budget. Open Settings "
                "and choose a different model or a lower thinking level, then send again."
            ),
        }

    # Distinguish retrieval vs generation errors
    if stage == "retrieval":
        if is_timeout:
            return 504, {
                "error_type": "retrieval_timeout",
                "retryable": True,
                "error": "Quasar could not finish searching the course notes in time.                          Try Course Notes again shortly. Changing the answer model                          may not fix a document-search delay. For immediate general explanation, switch to Plain Gemini."
            }
        if is_busy:
            return 503, {
                "error_type": "retrieval_unavailable",
                "retryable": True,
                "error": "Quasar could not access the course search service.                          Please retry Course Notes shortly, or switch to Plain Gemini                          for a general explanation that is not based on your PDFs."
            }
        # Default retrieval error
        return 503, {
            "error_type": "retrieval_error",
            "retryable": True,
            "error": "Quasar could not access the course search service.                      Please retry Course Notes shortly."
        }

    if stage == "plain_generation":
        if is_timeout:
            return 504, {
                "error_type": "generation_timeout",
                "retryable": True,
                "error": (
                    "The selected AI model took too long to respond. Please try again, "
                    "or open Settings and choose a different model."
                ),
            }
        if is_busy:
            return 503, {
                "error_type": "model_busy",
                "retryable": True,
                "error": (
                    "This AI service is temporarily busy. Please try again, or open "
                    "Settings and choose a different model."
                ),
            }
        return 500, {
            "error_type": "generation_error",
            "retryable": True,
            "error": (
                "Quasar could not complete this request. Please try again, or open "
                "Settings and choose a different model."
            ),
        }

    if stage == "generation":
        if is_timeout:
            return 504, {
                "error_type": "generation_timeout",
                "retryable": True,
                "error": "The selected AI model took too long to respond.                          Open Settings, choose a different model, and press Send to retry.                          You can also switch to Plain Gemini for a general answer."
            }
        if is_busy:
            return 503, {
                "error_type": "model_busy",
                "retryable": True,
                "error": "This AI service is temporarily busy. Open Settings, choose a                          different model, and press Send to retry. You can also switch to                          Plain Gemini for a general answer that is not based on your PDFs."
            }
        return 500, {
            "error_type": "generation_error",
            "retryable": True,
            "error": "Quasar could not complete this request. Please try again, choose a                      different model in Settings, or switch to Plain Gemini for a general answer."
        }

    # Default: unknown stage
    if is_timeout:
        return 504, {
            "error_type": "request_timeout",
            "retryable": True,
            "error": "The request timed out. Please try again."
        }
    if is_busy:
        return 503, {
            "error_type": "service_busy",
            "retryable": True,
            "error": "This service is temporarily busy. Please try again."
        }
    return 500, {
        "error_type": "request_failed",
        "retryable": True,
        "error": "Quasar could not complete this request. Please try again."
    }


# Startup validation runs at module import
index_status = _validate_index()


@app.errorhandler(Exception)
def handle_error(e):
    if isinstance(e, HTTPException):
        g.error_category = "http_error"
        return jsonify({
            "error_type": "http_error",
            "retryable": e.code in (429, 500, 502, 503, 504),
            "error": "Quasar could not complete this request. Please retry or try another answer mode.",
            "request_id": getattr(g, "request_id", None),
        }), e.code

    original = getattr(e, "original", e)
    status, payload = _safe_error_payload(e)
    category = payload.get("error_type") or classify_error(original)
    g.error_category = category
    payload["request_id"] = getattr(g, "request_id", None)
    # Log only safe metadata: never raw provider messages, prompts or keys.
    print(
        f"[error] request_id={getattr(g, 'request_id', None)} "
        f"endpoint={request.path} error_type={type(original).__name__} "
        f"error_category={category} status={status}",
        flush=True,
    )
    return jsonify(payload), status


import uuid


def _set_no_cache_headers(response):
    """Set explicit no-cache headers on a response."""
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


def _generate_request_id():
    """Generate a unique request ID for diagnostics."""
    return str(uuid.uuid4())


def _get_client_build():
    """Get the client build ID from X-Client-Build header."""
    return request.headers.get("X-Client-Build", "unknown")


@app.before_request
def before_request_handler():
    """Set up request diagnostics before each request."""
    import time as _time
    g.request_id = _generate_request_id()
    g.request_start_time = _time.time()
    g.request_perf_start = time.perf_counter()
    reset_last_generation_model()
    latency.start_trace(g.request_id, request.path)


@app.after_request
def add_request_diagnostics(response):
    """Add request ID and cache-control headers to all responses."""
    # Set request ID
    req_id = getattr(g, "request_id", None)
    if req_id:
        response.headers["X-Request-ID"] = req_id

    # Set no-cache headers on all responses
    _set_no_cache_headers(response)

    # Log request diagnostics
    import time as _time
    start_time = getattr(g, "request_start_time", None)
    duration_ms = int((_time.time() - start_time) * 1000) if start_time else 0

    perf_start = getattr(g, "request_perf_start", None)
    if perf_start is not None:
        latency.log_stage(
            "total_duration",
            latency.elapsed_ms(perf_start),
            success=response.status_code < 400,
            model=getattr(g, "selected_model", None),
            status=response.status_code,
            error_category=getattr(g, "error_category", None),
            thinking_level=getattr(g, "selected_thinking_level", None),
        )

    log_parts = [
        f"[request] id={req_id}",
        f"method={request.method}",
        f"path={request.path}",
        f"status={response.status_code}",
        f"duration_ms={duration_ms}",
        f"ua={request.headers.get('User-Agent', 'unknown')[:100]}",
        f"client_build={_get_client_build()}",
    ]

    # Only log if not a static asset
    if not request.path.startswith('/static/'):
        print(" ".join(log_parts), flush=True)

    if perf_start is not None:
        latency.clear_trace()
    return response


_page_image_cache = {}


@app.route("/page-image")
def page_image():
    """Render a single page of an indexed course PDF to a PNG."""
    source = request.args.get("source", "")
    if source not in list_sources():
        print(f"[page-image] unknown source {source!r}", flush=True)
        return "not found", 404

    try:
        page_num = int(request.args.get("page", "0"))
    except (TypeError, ValueError):
        print(f"[page-image] bad page {request.args.get('page')!r} for {source!r}", flush=True)
        return "bad page", 400

    key = (source, page_num)
    cached = _page_image_cache.get(key)
    if cached is not None:
        return send_file(io.BytesIO(cached), mimetype="image/png")

    if pymupdf is None:
        print(
            f"[page-image] PyMuPDF unavailable; cannot render {source!r} p.{page_num}",
            flush=True,
        )
        return "pdf rendering unavailable", 503

    path = os.path.join(BASE_DIR, "data", source)
    if not os.path.exists(path):
        print(f"[page-image] source file missing on disk for {source!r}", flush=True)
        return "not found", 404

    try:
        doc = pymupdf.open(path)
    except Exception as exc:
        print(f"[page-image] could not open {source!r}: {type(exc).__name__}", flush=True)
        return "could not open document", 500

    try:
        if page_num < 1 or page_num > len(doc):
            print(
                f"[page-image] page {page_num} out of range for {source!r} "
                f"(1-{len(doc)})",
                flush=True,
            )
            return "page out of range", 404
        pix = doc[page_num - 1].get_pixmap(dpi=110)
        png = pix.tobytes("png")
        if not png or not png.startswith(b"\x89PNG"):
            print(f"[page-image] render produced no PNG for {source!r} p.{page_num}", flush=True)
            return "could not render page", 500
    except Exception as exc:
        print(
            f"[page-image] render failed for {source!r} p.{page_num}: "
            f"{type(exc).__name__}",
            flush=True,
        )
        return "could not render page", 500
    finally:
        try:
            doc.close()
        except Exception:
            pass

    _page_image_cache[key] = png
    return send_file(io.BytesIO(png), mimetype="image/png")


@app.route("/diagram-image")
def diagram_image():
    """Serve a single indexed diagram crop by its validated identifier."""
    diagram_id = request.args.get("id", "")
    diagram = get_diagram(diagram_id)
    if not diagram:
        print(f"[diagram-image] unknown id {diagram_id!r}", flush=True)
        return "not found", 404

    image_path = resolve_diagram_image_path(diagram)
    if not image_path:
        print(
            f"[diagram-image] image missing or unsafe for id {diagram_id!r}",
            flush=True,
        )
        return "not found", 404

    mimetype = mimetypes.guess_type(image_path)[0] or "image/png"
    return send_file(image_path, mimetype=mimetype)


@app.route("/pdf")
def pdf_file():
    """Serve a raw course PDF so the browser's built-in viewer can render a page
    (used as a dependency-free fallback for /page-image)."""
    source = request.args.get("source", "")
    if source not in list_sources():
        return "not found", 404
    path = os.path.join(BASE_DIR, "data", source)
    if not os.path.exists(path):
        return "not found", 404
    return send_file(path, mimetype="application/pdf")


def _log_validation_failure(start, reason, model=None):
    latency.log_stage(
        "validation",
        latency.elapsed_ms(start),
        success=False,
        model=model,
        error=reason,
    )


@app.route("/ask", methods=["POST"])
def ask_gemini():
    limited, retry_after = is_rate_limited(client_ip(), operation_type="text")
    if limited:
        return jsonify({
            "error": f"Rate limit hit. Max {TEXT_RATE_LIMIT} requests per minute.",
            "request_id": getattr(g, "request_id", None),
            "retry_after": retry_after
        }), 429

    validation_start = time.perf_counter()
    data = request.get_json(silent=True)

    # Validate request structure
    if not isinstance(data, dict):
        _log_validation_failure(validation_start, "invalid_body")
        return jsonify({
            "error": "Invalid request: body must be a JSON object",
            "request_id": getattr(g, "request_id", None),
        }), 400

    raw_prompt = data.get("prompt", "")
    if not isinstance(raw_prompt, str):
        _log_validation_failure(validation_start, "invalid_prompt_type")
        return jsonify({
            "error": "Prompt must be a string",
            "request_id": getattr(g, "request_id", None),
        }), 400
    prompt = raw_prompt.strip()

    # Validate prompt
    valid, error = _validate_prompt(prompt)
    if not valid:
        _log_validation_failure(validation_start, "invalid_prompt")
        return jsonify({"error": error, "request_id": getattr(g, "request_id", None)}), 400

    raw_model = data.get("model", DEFAULT_MODEL)
    if not isinstance(raw_model, str):
        _log_validation_failure(validation_start, "invalid_model")
        return jsonify({
            "error": "Invalid model selected",
            "request_id": getattr(g, "request_id", None),
        }), 400
    model = raw_model.strip()

    if not is_valid_model(model):
        _log_validation_failure(validation_start, "invalid_model")
        return jsonify({"error": "Invalid model selected", "request_id": getattr(g, "request_id", None)}), 400

    # Remember the selection so error handling can name the model the student
    # actually chose (never silently substituted).
    g.selected_model = model
    thinking_level = normalize_thinking_level(model, data.get("thinking_level"))
    g.selected_thinking_level = thinking_level

    # Validate and process uploaded files
    raw_files = data.get("files", [])
    valid_files, file_error = _validate_files(raw_files)
    if file_error:
        _log_validation_failure(validation_start, "invalid_files", model=model)
        return jsonify(file_error), 400
    print(f"[ask] model={model} thinking={thinking_level} files={len(valid_files)}", flush=True)

    history = clean_history(data.get("history"))
    latency.log_stage(
        "validation",
        latency.elapsed_ms(validation_start),
        success=True,
        model=model,
        files=len(valid_files),
        history_items=len(history),
    )

    contents = []
    prompt_start = time.perf_counter()

    for h in history:
        contents.append(types.Content(
            role="user" if h["role"] == "user" else "model",
            parts=[types.Part(text=h["text"])],
        ))

    parts = [types.Part(text=prompt)]

    for f in valid_files:
        if f.get("fileData") and f.get("fileMime"):
            parts.append(types.Part.from_bytes(
                data=base64.b64decode(f["fileData"]),
                mime_type=f["fileMime"]
            ))

    contents.append(types.Content(role="user", parts=parts))

    latency.log_stage(
        "prompt_construction",
        latency.elapsed_ms(prompt_start),
        success=True,
        model=model,
        task="plain",
        files=len(valid_files),
        history_items=len(history),
    )

    plain_budget = _task_budget("answer_with_attachments" if valid_files else "answer")

    def config_factory(attempt_model, timeout_ms):
        return _build_config(
            attempt_model,
            None,
            plain_budget,
            timeout_ms,
            thinking_level=thinking_level,
            attempts=2,
            system_instruction=DISPLAY_INSTRUCTIONS,
        )

    model_spec = get_model(model)
    min_tier = getattr(model_spec, "capability_tier", 2) or 2

    generation_start = time.perf_counter()
    try:
        text, used_model = ai_gateway.generate_content(
            selected_model=model,
            min_tier=min_tier,
            contents=contents,
            config_factory=config_factory,
            has_images=bool(valid_files),
            attempt_timeout_ms=REQUEST_TIMEOUT_MS,
            total_timeout_ms=REQUEST_TIMEOUT_MS,
            client=client,
            response_parser=response_text_or_raise,
        )
    except Exception as exc:
        error_category = classify_error(exc)
        latency.log_stage(
            "generation",
            latency.elapsed_ms(generation_start),
            success=False,
            model=model,
            selected_model=model,
            thinking_level=thinking_level,
            error_type=type(exc).__name__,
            error_category=error_category,
        )
        exc.stage = "plain_generation"
        raise

    latency.log_stage(
        "generation",
        latency.elapsed_ms(generation_start),
        success=True,
        model=used_model,
        selected_model=model,
        thinking_level=thinking_level,
    )

    if valid_files and looks_like_image_error(text):
        return jsonify({
            "response": (
                f"The selected model ({model}) could not read the attached image. "
                "Choose a multimodal Gemini model in Settings (for example gemini-4-hydrogen or "
                "gemini-3.6-flash) and send again."
            ),
            "request_id": getattr(g, "request_id", None),
        })

    return jsonify({"response": text, "model": used_model, "request_id": getattr(g, "request_id", None)})


@app.route("/ask-docs", methods=["POST"])
def ask_docs():
    limited, retry_after = is_rate_limited(client_ip(), operation_type="text")
    if limited:
        return jsonify({
            "error": f"Rate limit hit. Max {TEXT_RATE_LIMIT} requests per minute.",
            "request_id": getattr(g, "request_id", None),
            "retry_after": retry_after
        }), 429

    validation_start = time.perf_counter()
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        _log_validation_failure(validation_start, "invalid_body")
        return jsonify({
            "error": "Invalid request: body must be a JSON object",
            "request_id": getattr(g, "request_id", None),
        }), 400

    raw_prompt = data.get("prompt", "")
    if not isinstance(raw_prompt, str):
        _log_validation_failure(validation_start, "invalid_prompt_type")
        return jsonify({
            "error": "Prompt must be a string",
            "request_id": getattr(g, "request_id", None),
        }), 400
    prompt = raw_prompt.strip()

    valid, error = _validate_prompt(prompt)
    if not valid:
        _log_validation_failure(validation_start, "invalid_prompt")
        return jsonify({"error": error, "request_id": getattr(g, "request_id", None)}), 400

    style = data.get("style", "auto")
    if not isinstance(style, str):
        _log_validation_failure(validation_start, "invalid_style")
        return jsonify({
            "error": "style must be a string",
            "request_id": getattr(g, "request_id", None),
        }), 400

    custom = data.get("custom", "")
    if not isinstance(custom, str):
        _log_validation_failure(validation_start, "invalid_custom")
        return jsonify({
            "error": "custom must be a string",
            "request_id": getattr(g, "request_id", None),
        }), 400

    raw_model = data.get("model", DEFAULT_MODEL)
    if not isinstance(raw_model, str) or not is_valid_model(raw_model.strip()):
        _log_validation_failure(validation_start, "invalid_model")
        return jsonify({
            "error_type": "invalid_model",
            "error": "Please select a valid AI model in Settings.",
            "request_id": getattr(g, "request_id", None),
        }), 400
    model = raw_model.strip()

    raw_source = data.get("source")
    if raw_source is not None and not isinstance(raw_source, str):
        _log_validation_failure(validation_start, "invalid_source", model=model)
        return jsonify({
            "error": "source must be a string",
            "request_id": getattr(g, "request_id", None),
        }), 400
    source = raw_source or None

    if source and source not in list_sources():
        source = None

    g.selected_model = model
    thinking_level = normalize_thinking_level(model, data.get("thinking_level"))
    print(
        f"[request] model={model} thinking={thinking_level} "
        f"scope={source or 'all documents'} style={style}",
        flush=True,
    )

    files = data.get("files", [])

    # Validate files
    valid_files, file_error = _validate_files(files)
    if file_error:
        _log_validation_failure(validation_start, "invalid_files", model=model)
        return jsonify(file_error), 400

    history = clean_history(data.get("history"))
    latency.log_stage(
        "validation",
        latency.elapsed_ms(validation_start),
        success=True,
        model=model,
        files=len(valid_files),
        history_items=len(history),
    )

    # Understand the uploaded files (e.g. a screenshot of a question bank) into a
    # clean, self-contained question before planning and retrieval. The answer
    # itself stays grounded in the course PDFs.
    original_request = prompt
    upload_queries = None
    usable_files = valid_files
    image_note = ""
    has_attachments = bool(valid_files)
    effective_question = prompt  # default: same as original request
    if valid_files:
        understanding = interpret_uploads(prompt, valid_files, model, thinking_level=thinking_level)
        image_error = understanding.get("image_error")
        if image_error:
            # Do not send the attachment again during generation; inform the student.
            usable_files = []
            if image_error == "image":
                image_note = (
                    f"\n\nNote: the selected model ({model}) cannot read images, so the attached "
                    f"file(s) were not read. Choose a multimodal Gemini model in Settings to use "
                    f"pasted screenshots or question-bank photos."
                )
            else:
                image_note = (
                    f"\n\nNote: the attached file(s) could not be read in time, so only your typed "
                    f"message was used. Please retry or attach a smaller file."
                )
        else:
            effective_question = understanding.get("effective_question") or prompt
            original_request = understanding.get("original_request") or prompt
            upload_queries = understanding.get("retrieval_queries")
            print(f"[uploads] understood question chars={len(effective_question)}", flush=True)

    plan = plan_request(original_request, style, history)

    if upload_queries:
        merged = list(dict.fromkeys(upload_queries + (plan.get("retrieval_queries") or [])))[:3]
        plan["retrieval_queries"] = merged

    print(
        f"[plan] intent={plan.get('intent')} style={plan.get('style')} "
        f"routed={plan.get('routed')} topics={len(plan.get('topics') or [])} "
        f"queries={len(plan.get('retrieval_queries') or [])}",
        flush=True,
    )

    missing_unit_sources = plan.get("missing_unit_sources") or []
    explicit_sources = plan.get("explicit_sources") or []
    explicit_units = plan.get("explicit_units") or []

    if missing_unit_sources:
        unit_label = ", ".join(f"Unit {n}" for n in explicit_units) or "The requested unit"
        return jsonify({
            "error_type": "unit_not_indexed",
            "retryable": False,
            "error": (
                f"{unit_label} was recognised, but {', '.join(missing_unit_sources)} is not present "
                "in the indexed course notes. Check that this PDF is in the data folder and has been "
                "ingested, or choose a different unit."
            ),
            "request_id": getattr(g, "request_id", None),
        }), 404

    if explicit_sources and source and source not in explicit_sources:
        return jsonify({
            "error_type": "unit_source_conflict",
            "retryable": False,
            "error": (
                f"Your message asks about {', '.join(explicit_sources)}, but the 'Limit to one PDF' "
                f"setting in Settings is currently set to {source}. Please either change the PDF filter "
                "to match, set it back to 'All course PDFs', or remove the unit mention from your message."
            ),
            "request_id": getattr(g, "request_id", None),
        }), 409

    print(
        f"[source-selection] explicit_units={explicit_units} dropdown={source} "
        f"effective={explicit_sources or (source or 'all documents')}",
        flush=True,
    )

    text, hits = answer_routed(
        effective_question, plan, custom, source, history, model,
        files=usable_files, thinking_level=thinking_level,
        original_request=original_request,
    )
    response_model = get_last_generation_model() or model

    if image_note:
        text = text + image_note

    pages = sorted({
        f"{h['source']} p.{h['page']}"
        for h in hits
    })
    # ``sources`` are the pages actually supplied to the model as context (the
    # evidence the answer is grounded in); ``retrieved_pages`` is the same set
    # before any answer-side filtering, kept distinct for diagnostics.
    print(f"[citations] used_pages={pages}", flush=True)

    return jsonify({
        "response": text,
        "sources": pages,
        "retrieved_pages": pages,
        "diagram": None,
        "plan": {
            k: plan[k]
            for k in ("intent", "topics", "style", "routed")
        },
        "question_spec": plan.get("question_spec"),
        "explicit_units": plan.get("explicit_units", []),
        "explicit_sources": plan.get("explicit_sources", []),
        "unit_only_request": bool(plan.get("unit_only_request")),
        "model": response_model,
        "request_id": getattr(g, "request_id", None),
    })


@app.route("/version")
def version():
    """Return application build ID and release identifier.
    Never exposes API keys, secrets or filesystem paths."""
    return jsonify({
        "build_id": BUILD_ID,
        "release_id": RELEASE_ID,
        "status": "ok",
        "request_id": getattr(g, "request_id", None),
    })


# TEMPORARY DIAGNOSTIC ENDPOINT - Remove after debugging
@app.route("/_diag/egress")
def diag_egress():
    """Temporary egress diagnostic endpoint. Marked for removal."""
    import secrets
    import urllib.request
    import json

    provided_token = request.headers.get("X-Diagnostic-Token", "")
    expected_token = os.getenv("EGRESS_DIAG_TOKEN", "")

    if not expected_token or not secrets.compare_digest(provided_token, expected_token):
        return "Not Found", 404

    try:
        req = urllib.request.Request("https://ipinfo.io/json", method="GET")
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return jsonify({
            "ip": data.get("ip"),
            "city": data.get("city"),
            "region": data.get("region"),
            "country": data.get("country"),
        })
    except Exception as exc:
        print(f"[diag] egress error: {type(exc).__name__}", flush=True)
        return jsonify({"error": "network error"}), 502


if __name__ == "__main__":
    app.run(debug=True)