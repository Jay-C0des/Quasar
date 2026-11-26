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
        return jsonify({"error": f"Rate limit hit. Max {RATE_LIMIT} requests per minute."}), 429

    data = request.get_json(silent=True) or {}
    prompt = data.get("prompt", "").strip()
    model = data.get("model", "gemini-3.5-flash-lite").strip()

    if not prompt:
        return jsonify({"error": "Prompt cannot be empty"}), 400
    if model not in ALLOWED_MODELS:
        return jsonify({"error": "Invalid model selected"}), 400

    files = data.get("files", [])

    contents = [prompt]
    for f in files:
        if f.get("fileData") and f.get("fileMime"):
            contents.append(types.Part.from_bytes(
                data=base64.b64decode(f["fileData"]),
                mime_type=f["fileMime"]
            ))

    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(
            http_options=types.HttpOptions(timeout=50000, retry_options=types.HttpRetryOptions(attempts=1)),
        ),
    )
    return jsonify({"response": response.text})

@app.route("/ask-docs", methods=["POST"])
def ask_docs():
    if is_rate_limited(client_ip()):
        return jsonify({"error": f"Rate limit hit. Max {RATE_LIMIT} requests per minute."}), 429

    data = request.get_json(silent=True) or {}
    prompt = data.get("prompt", "").strip()
    if not prompt:
        return jsonify({"error": "Prompt cannot be empty"}), 400

    style = data.get("style", "auto")
    custom = data.get("custom", "")
    source = data.get("source") or None
    if source and source not in list_sources():
        source = None

    plan = plan_request(prompt, style)
    text, hits = answer_routed(prompt, plan, custom, source)
    pages = sorted({f"{h['source']} p.{h['page']}" for h in hits})
    return jsonify({
        "response": text,
        "sources": pages,
        "plan": {k: plan[k] for k in ("intent", "topics", "style", "routed")},
    })

if __name__ == "__main__":
    app.run(debug=True)