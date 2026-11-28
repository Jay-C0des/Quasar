import os
import time
import base64
import traceback
from collections import defaultdict

from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify
from google import genai
from google.genai import types
from werkzeug.exceptions import HTTPException

load_dotenv()

from step3_route import plan_request
from step4_retrieve import list_sources
from step5_generate import answer_routed

app = Flask(__name__)

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

ALLOWED_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
]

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

RATE_LIMIT = 5
WINDOW = 60
request_log = defaultdict(list)


def client_ip():
    forwarded = request.headers.get("X-Forwarded-For", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.remote_addr


def is_rate_limited(ip):
    now = time.time()
    request_log[ip] = [t for t in request_log[ip] if now - t < WINDOW]
    if len(request_log[ip]) >= RATE_LIMIT:
        return True
    request_log[ip].append(now)
    return False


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


def _safe_error_payload(error):
    """Convert provider/server errors into user-friendly messages without raw codes."""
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

    if stage == "retrieval":
        if is_timeout:
            return 504, {
                "error_type": "retrieval_timeout",
                "retryable": True,
                "error": "Quasar could not finish searching the course notes in time. Try Course Notes again shortly. Changing the Gemini answer model may not fix a document-search delay. For an immediate general explanation, switch to Plain Gemini; it will not use your PDFs."
            }
        return 503, {
            "error_type": "retrieval_unavailable",
            "retryable": True,
            "error": "Quasar could not access the course search service. Please retry Course Notes shortly, or switch to Plain Gemini for a general explanation that is not based on your PDFs."
        }

    if is_timeout:
        return 504, {
            "error_type": "generation_timeout",
            "retryable": True,
            "error": "The selected AI model took too long to respond. Open Settings, choose a different model, and press Send to retry. You can also switch to Plain Gemini for a general answer; that mode will not use your course PDFs."
        }

    if is_busy:
        return 503 if code != 429 else 429, {
            "error_type": "model_busy",
            "retryable": True,
            "error": "This AI service is temporarily busy. Open Settings, choose a different model, and press Send to retry. You can also switch to Plain Gemini for a general answer; that mode will not use your course PDFs."
        }

    return 500, {
        "error_type": "request_failed",
        "retryable": True,
        "error": "Quasar could not complete this request. Please try again, choose a different model in Settings, or switch to Plain Gemini for a general answer."
    }


@app.errorhandler(Exception)
def handle_error(e):
    if isinstance(e, HTTPException):
        return jsonify({
            "error_type": "http_error",
            "retryable": e.code in (429, 500, 502, 503, 504),
            "error": "Quasar could not complete this request. Please retry or try another answer mode."
        }), e.code

    traceback.print_exc()
    status, payload = _safe_error_payload(e)
    return jsonify(payload), status


@app.route("/")
def home():
    return render_template("index.html", models=ALLOWED_MODELS)


@app.route("/sources")
def sources():
    return jsonify({"sources": list_sources()})


@app.route("/ask", methods=["POST"])
def ask_gemini():
    if is_rate_limited(client_ip()):
        return jsonify({
            "error": f"Rate limit hit. Max {RATE_LIMIT} requests per minute."
        }), 429

    data = request.get_json(silent=True) or {}

    prompt = data.get("prompt", "").strip()
    model = data.get("model", "gemini-3.5-flash-lite").strip()

    if not prompt:
        return jsonify({"error": "Prompt cannot be empty"}), 400

    if model not in ALLOWED_MODELS:
        return jsonify({"error": "Invalid model selected"}), 400

    files = data.get("files", [])
    history = clean_history(data.get("history"))

    contents = []

    for h in history:
        contents.append(types.Content(
            role="user" if h["role"] == "user" else "model",
            parts=[types.Part(text=h["text"])],
        ))

    parts = [types.Part(text=prompt)]

    for f in files:
        if f.get("fileData") and f.get("fileMime"):
            parts.append(types.Part.from_bytes(
                data=base64.b64decode(f["fileData"]),
                mime_type=f["fileMime"]
            ))

    contents.append(types.Content(role="user", parts=parts))

    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=DISPLAY_INSTRUCTIONS,
            http_options=types.HttpOptions(
                timeout=90000,
                retry_options=types.HttpRetryOptions(attempts=2)
            ),
        ),
    )

    return jsonify({"response": response.text})


@app.route("/ask-docs", methods=["POST"])
def ask_docs():
    if is_rate_limited(client_ip()):
        return jsonify({
            "error": f"Rate limit hit. Max {RATE_LIMIT} requests per minute."
        }), 429

    data = request.get_json(silent=True) or {}

    prompt = data.get("prompt", "").strip()

    if not prompt:
        return jsonify({"error": "Prompt cannot be empty"}), 400

    style = data.get("style", "auto")
    custom = data.get("custom", "")
    model = str(data.get("model", "gemini-3.5-flash-lite")).strip()

    if model not in ALLOWED_MODELS:
        return jsonify({"error_type": "invalid_model", "error": "Please select a valid AI model in Settings."}), 400

    source = data.get("source") or None

    if source and source not in list_sources():
        source = None

    history = clean_history(data.get("history"))

    plan = plan_request(prompt, style, history)

    print(f"[plan] {plan}", flush=True)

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
            )
        }), 404

    if explicit_sources and source and source not in explicit_sources:
        return jsonify({
            "error_type": "unit_source_conflict",
            "retryable": False,
            "error": (
                f"Your message asks about {', '.join(explicit_sources)}, but the 'Limit to one PDF' "
                f"setting in Settings is currently set to {source}. Please either change the PDF filter "
                "to match, set it back to 'All course PDFs', or remove the unit mention from your message."
            )
        }), 409

    print(
        f"[source-selection] explicit_units={explicit_units} dropdown={source} "
        f"effective={explicit_sources or (source or 'all documents')}",
        flush=True,
    )

    text, hits = answer_routed(prompt, plan, custom, source, history, model)

    pages = sorted({
        f"{h['source']} p.{h['page']}"
        for h in hits
    })

    return jsonify({
        "response": text,
        "sources": pages,
        "plan": {
            k: plan[k]
            for k in ("intent", "topics", "style", "routed")
        },
        "question_spec": plan.get("question_spec"),
        "explicit_units": plan.get("explicit_units", []),
        "explicit_sources": plan.get("explicit_sources", []),
        "unit_only_request": bool(plan.get("unit_only_request")),
        "model": model,
    })


if __name__ == "__main__":
    app.run(debug=True)