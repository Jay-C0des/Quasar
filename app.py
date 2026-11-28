import os
import time
import base64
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


@app.errorhandler(Exception)
def handle_error(e):
    if isinstance(e, HTTPException):
        return e
    return jsonify({"error": str(e)}), 500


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

    # Earlier turns are added as normal chat turns.
    contents = []

    for h in history:
        contents.append(types.Content(
            role="user" if h["role"] == "user" else "model",
            parts=[types.Part(text=h["text"])],
        ))

    # Add the current question.
    parts = [types.Part(text=prompt)]

    # Add attached files.
    for f in files:
        if f.get("fileData") and f.get("fileMime"):
            parts.append(types.Part.from_bytes(
                data=base64.b64decode(f["fileData"]),
                mime_type=f["fileMime"]
            ))

    contents.append(types.Content(role="user", parts=parts))

    # Generate the response using Gemini.
    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=DISPLAY_INSTRUCTIONS,
            http_options=types.HttpOptions(
                timeout=50000,
                retry_options=types.HttpRetryOptions(attempts=1)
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

    source = data.get("source") or None

    if source and source not in list_sources():
        source = None

    history = clean_history(data.get("history"))

    # Plan the user's request using the AI router.
    plan = plan_request(prompt, style, history)

    print(f"[plan] {plan}", flush=True)

    # Retrieve relevant course material and generate the answer.
    text, hits = answer_routed(
        prompt,
        plan,
        custom,
        source,
        history
    )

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
    })


if __name__ == "__main__":
    app.run(debug=True)