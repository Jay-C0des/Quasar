import os

# Read the current app.py
with open(r'D:\Development\GEMINI_API\app.py', 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()

# 1. Add BUILD_ID after BASE_DIR definition
old_base = 'BASE_DIR = os.path.dirname(os.path.abspath(__file__))'
new_base = '''BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Build ID from Render's git commit or local fallback
BUILD_ID = os.getenv("RENDER_GIT_COMMIT", "dev")[:12]
RELEASE_ID = os.getenv("RENDER_GIT_COMMIT", "dev")'''
content = content.replace(old_base, new_base)

# 2. Add rate limit config after RATE_LIMIT definition
old_rate = 'RATE_LIMIT = 5\nWINDOW = 60\nrequest_log = defaultdict(list)'
new_rate = '''# Rate limit config (configurable via environment)
RATE_LIMIT = int(os.getenv("RATE_LIMIT", "5"))
WINDOW = int(os.getenv("RATE_WINDOW", "60"))
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "120"))
request_log = defaultdict(list)'''
content = content.replace(old_rate, new_rate)

# 3. Update client_ip to use trusted proxy info
old_client_ip = '''def client_ip():
    forwarded = request.headers.get("X-Forwarded-For", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.remote_addr'''
new_client_ip = '''def client_ip():
    # Render provides client IP via X-Forwarded-For
    forwarded = request.headers.get("X-Forwarded-For", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.remote_addr or "unknown"'''
content = content.replace(old_client_ip, new_client_ip)

# 4. Add Cache-Control headers helper after clean_history function
# Find the end of clean_history and add helper
import_marker = '    return cleaned\n\n\n'
cache_helper = '''    return cleaned


def _set_no_cache_headers(response):
    """Set explicit no-cache headers on a response."""
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


def _generate_request_id():
    """Generate a unique request ID for diagnostics."""
    import uuid
    return str(uuid.uuid4())


def _get_client_build():
    """Get the client build ID from X-Client-Build header."""
    return request.headers.get("X-Client-Build", "unknown")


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
    
    return response


@app.before_request
def before_request_handler():
    """Set up request diagnostics before each request."""
    import time as _time
    g.request_id = _generate_request_id()
    g.request_start_time = _time.time()
'''
content = content.replace(import_marker, cache_helper, 1)

# 5. Add Flask g import
content = content.replace(
    'from flask import Flask, render_template, request, jsonify, send_file',
    'from flask import Flask, render_template, request, jsonify, send_file, g'
)

# 6. Add /version endpoint after /healthz endpoint
# Find the end of healthz function
healthz_end = '''    else:
        return jsonify(response), 200


if __name__ == "__main__":'''
version_endpoint = '''    else:
        return jsonify(response), 200


@app.route("/version")
def version():
    """Return application build ID and release identifier.
    Never exposes API keys, secrets or filesystem paths."""
    return jsonify({
        "build_id": BUILD_ID,
        "release_id": RELEASE_ID,
        "status": "ok",
    })


if __name__ == "__main__":'''
content = content.replace(healthz_end, version_endpoint)

# 7. Update handle_error to include request_id in JSON responses
old_handle_error = '''    traceback.print_exc()
    status, payload = _safe_error_payload(e)
    return jsonify(payload), status'''
new_handle_error = '''    traceback.print_exc()
    status, payload = _safe_error_payload(e)
    payload["request_id"] = getattr(g, "request_id", None)
    return jsonify(payload), status'''
content = content.replace(old_handle_error, new_handle_error)

# 8. Add request_id to /ask and /ask-docs responses
# In ask_gemini, add request_id to return
old_ask_return = '''    return jsonify({"response": text})'''
new_ask_return = '''    return jsonify({"response": text, "request_id": getattr(g, "request_id", None)})'''
content = content.replace(old_ask_return, new_ask_return)

# In ask_docs, add request_id to return
old_ask_docs_return = '''        "model": model,
    })'''
new_ask_docs_return = '''        "model": model,
        "request_id": getattr(g, "request_id", None),
    })'''
content = content.replace(old_ask_docs_return, new_ask_docs_return)

# 9. Add request_id to error responses in /ask and /ask-docs
# Add request_id to rate limit errors
old_rate_limit_ask = '''        return jsonify({
            "error": f"Rate limit hit. Max {RATE_LIMIT} requests per minute."
        }), 429'''
new_rate_limit_ask = '''        return jsonify({
            "error": f"Rate limit hit. Max {RATE_LIMIT} requests per minute.",
            "request_id": getattr(g, "request_id", None),
        }), 429'''
content = content.replace(old_rate_limit_ask, new_rate_limit_ask)

# Add request_id to empty prompt errors
old_empty_prompt = '''        return jsonify({"error": "Prompt cannot be empty"}), 400'''
new_empty_prompt = '''        return jsonify({"error": "Prompt cannot be empty", "request_id": getattr(g, "request_id", None)}), 400'''
content = content.replace(old_empty_prompt, new_empty_prompt)

# Add request_id to invalid model errors
old_invalid_model = '''        return jsonify({"error": "Invalid model selected"}), 400'''
new_invalid_model = '''        return jsonify({"error": "Invalid model selected", "request_id": getattr(g, "request_id", None)}), 400'''
content = content.replace(old_invalid_model, new_invalid_model)

# Add request_id to ask-docs invalid model
old_ask_docs_invalid = '''        return jsonify({"error_type": "invalid_model", "error": "Please select a valid model in Settings."}), 400'''
new_ask_docs_invalid = '''        return jsonify({"error_type": "invalid_model", "error": "Please select a valid model in Settings.", "request_id": getattr(g, "request_id", None)}), 400'''
content = content.replace(old_ask_docs_invalid, new_ask_docs_invalid)

# Add request_id to ask-docs empty prompt
old_ask_docs_empty = '''        return jsonify({"error": "Prompt cannot be empty"}), 400'''
new_ask_docs_empty = '''        return jsonify({"error": "Prompt cannot be empty", "request_id": getattr(g, "request_id", None)}), 400'''
content = content.replace(old_ask_docs_empty, new_ask_docs_empty)

# 10. Add /version to no-cache and add meta tag to home route
old_home = '''@app.route("/")
def home():
    return render_template("index.html", models=ALLOWED_MODELS)'''
new_home = '''@app.route("/")
def home():
    response = make_response(render_template("index.html", models=ALLOWED_MODELS, build_id=BUILD_ID))
    _set_no_cache_headers(response)
    return response'''
content = content.replace(old_home, new_home)

# Add make_response import
content = content.replace(
    'from flask import Flask, render_template, request, jsonify, send_file, g',
    'from flask import Flask, render_template, request, jsonify, send_file, g, make_response'
)

# 11. Add X-Request-ID to /sources response
old_sources = '''@app.route("/sources")
def sources():
    return jsonify({"sources": list_sources()})'''
new_sources = '''@app.route("/sources")
def sources():
    return jsonify({"sources": list_sources(), "request_id": getattr(g, "request_id", None)})'''
content = content.replace(old_sources, new_sources)

# 12. Add X-Request-ID to /healthz response
old_healthz = '''    return jsonify(response), 200'''
new_healthz = '''    response["request_id"] = getattr(g, "request_id", None)
    return jsonify(response), 200'''
content = content.replace(old_healthz, new_healthz, 1)

# 13. Add X-Request-ID to /version response
content = content.replace(
    '''    return jsonify({
        "build_id": BUILD_ID,
        "release_id": RELEASE_ID,
        "status": "ok",
    })''',
    '''    return jsonify({
        "build_id": BUILD_ID,
        "release_id": RELEASE_ID,
        "status": "ok",
        "request_id": getattr(g, "request_id", None),
    })'''
)

# 14. Update is_rate_limited to use configurable limit
# Already done via RATE_LIMIT env var

# Write the modified content back
with open(r'D:\Development\GEMINI_API\app.py', 'w', encoding='utf-8') as f:
    f.write(content)

print("app.py modified successfully")