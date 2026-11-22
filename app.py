from flask import Flask, render_template, request, jsonify
from google import genai
from dotenv import load_dotenv
from collections import defaultdict
import os, time

from typer import prompt
from step5_generate import answer as rag_answer

load_dotenv()

app = Flask(__name__)

API_KEY = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=API_KEY)

ALLOWED_MODELS = [
    "gemini-3.5-flash-lite",   # fastest, lightest — best for quick responses
    "gemini-3.1-flash-lite",   # slightly older lite model
    "gemini-3.6-flash",        # more capable, still free
    "gemini-3.8-flash",        # most capable free model
]
# Rate limit: 5 requests per minute per IP
RATE_LIMIT = 5
WINDOW = 60  # seconds
request_log = defaultdict(list)

def is_rate_limited(ip):
    now = time.time()
    timestamps = request_log[ip]
    # Keep only timestamps within the last 60s
    request_log[ip] = [t for t in timestamps if now - t < WINDOW]
    if len(request_log[ip]) >= RATE_LIMIT:
        return True
    request_log[ip].append(now)
    return False

@app.route("/")
def home():
    return render_template("index.html", models=ALLOWED_MODELS)

@app.route("/ask", methods=["POST"])
def ask_gemini():
    try:
        ip = request.remote_addr

        if is_rate_limited(ip):
            return jsonify({
                "error": f"Rate limit hit. Max {RATE_LIMIT} requests per minute."
            }), 429

        data = request.get_json()
        prompt = data.get("prompt", "").strip()
        model = data.get("model", "gemini-3.5-flash-lite").strip()

        if not prompt:
            return jsonify({"error": "Prompt cannot be empty"}), 400

        if model not in ALLOWED_MODELS:
            return jsonify({"error": "Invalid model selected"}), 400

        response = client.models.generate_content(
            model=model,
            contents=prompt
        )

        return jsonify({"response": response.text})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/ask-docs", methods=["POST"])
def ask_docs():
    try:
        ip = request.remote_addr
        if is_rate_limited(ip):
            return jsonify({
                "error": f"Rate limit hit. Max {RATE_LIMIT} requests per minute."
            }), 429

        data = request.get_json()
        prompt = data.get("prompt", "").strip()
        if not prompt:
            return jsonify({"error": "Prompt cannot be empty"}), 400

        style = data.get("style", "standard")
        custom = data.get("custom", "")

        text, hits = rag_answer(prompt, style, custom)
        pages = sorted({f"{h['source']} p.{h['page']}" for h in hits})

        return jsonify({
            "response": text,
            "sources": pages,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)