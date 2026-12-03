import os

with open(r'D:\Development\GEMINI_API\app.py', 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()

# Add the helper functions before the home route
helper_functions = '''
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


'''

# Insert before @app.route("/")
marker = '@app.route("/")\ndef home():'
if marker in content:
    content = content.replace(marker, helper_functions + marker, 1)
    print("Added helper functions before home route")
else:
    print("Could not find home route marker")

# Write back
with open(r'D:\Development\GEMINI_API\app.py', 'w', encoding='utf-8') as f:
    f.write(content)
print("app.py updated")