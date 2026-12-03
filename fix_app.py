import os

filepath = r'D:\Development\GEMINI_API\app.py'
with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()

# 1. Add import json after traceback import
content = content.replace(
    'import traceback\nfrom collections import defaultdict',
    'import traceback\nimport json\nfrom collections import defaultdict'
)
print('Step 1: added import json')

# 2. Add _validate_index() function after clean_history()
# The clean_history function ends with '    return cleaned'
# Followed by two blank lines, then 'def client_ip():'
pattern = '    return cleaned\n\n\ndef client_ip():'
replacement = '''    return cleaned


def _validate_index():
    \"\"\"Validate the text-index assets and return status dict.
    Never exposes API keys, env vars or filesystem paths in its output.\"\"'''
if pattern in content:
    content = content.replace(pattern, replacement, 1)
    print('Step 2: added _validate_index function marker')
else:
    print('Step 2: pattern not found, trying alternative')
    pattern2 = '    return cleaned\n\n\ndef client_ip()'
    if pattern2 in content:
        content = content.replace(pattern2, replacement, 1)
        print('Step 2: added _validate_index function marker (alt)')

# 3. Add startup validation call after the import block and before the first route
# Insert after the _safe_error_payload function definition
# Find the pattern at the end of _safe_error_payload
target = """    return 500, {\n        \"error_type\": \"request_failed\",\n        \"retryable\": True,\n        \"error\": \"Quasar could not complete this request. Please try again, choose a different model in Settings, or switch to Plain Gemini for a general answer.\"\n    }\n\n\n@app.errorhandler"""

replacement3 = """    return 500, {\n        \"error_type\": \"request_failed\",\n        \"retryable\": True,\n        \"error\": \"Quasar could not complete this request. Please try again, choose a different model in Settings, or switch to Plain Gemini for a general answer.\"\n    }\n\n\n# Startup validation runs at module import\nindex_status = _validate_index()\n\n\n@app.errorhandler"""

if target in content:
    content = content.replace(target, replacement3, 1)
    print('Step 3: added startup validation call')
else:
    print('Step 3: target pattern not found')

# 4. Add /healthz endpoint after /sources route
healthz_target = '''@app.route("/sources")
def sources():
    return jsonify({"sources": list_sources()})'''

healthz_replacement = '''@app.route("/sources")
def sources():
    return jsonify({"sources": list_sources()})


@app.route("/healthz")
def healthz():
    \"\"\"Lightweight health check reporting application and index status.
    Never exposes API keys, environment variables or filesystem paths.\"\"\"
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
        return jsonify(response), 200'''

if healthz_target in content:
    content = content.replace(healthz_target, healthz_replacement, 1)
    print('Step 4: added /healthz endpoint')
else:
    print('Step 4: target pattern not found')

# 5. Replace _safe_error_payload function
old_payload = """def _safe_error_payload(error):
    \"\"\"Convert provider/server errors into user-friendly messages without raw codes.\"\"\"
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
    }"""

new_payload = """def _safe_error_payload(error):
    \"\"\"Convert provider/server errors into user-friendly messages, distinguishing
    between missing assets, API failures, retrieval errors, and generation errors.\"\"\"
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

    # Distinguish retrieval vs generation errors
    if stage == "retrieval":
        if is_timeout:
            return 504, {
                "error_type": "retrieval_timeout",
                "retryable": True,
                "error": "Quasar could not finish searching the course notes in time. \
                         Try Course Notes again shortly. Changing the answer model \
                         may not fix a document-search delay. For immediate general \
                         explanation, switch to Plain Gemini."
            }
        if is_busy:
            return 503, {
                "error_type": "retrieval_unavailable",
                "retryable": True,
                "error": "Quasar could not access the course search service. \
                         Please retry Course Notes shortly, or switch to Plain Gemini \
                         for a general explanation that is not based on your PDFs."
            }
        # Default retrieval error
        return 503, {
            "error_type": "retrieval_error",
            "retryable": True,
            "error": "Quasar could not access the course search service. \
                     Please retry Course Notes shortly."
        }

    if stage == "generation":
        if is_timeout:
            return 504, {
                "error_type": "generation_timeout",
                "retryable": True,
                "error": "The selected AI model took too long to respond. \
                         Open Settings, choose a different model, and press Send to retry. \
                         You can also switch to Plain Gemini for a general answer."
            }
        if is_busy:
            return 503, {
                "error_type": "model_busy",
                "retryable": True,
                "error": "This AI service is temporarily busy. Open Settings, choose a \
                         different model, and press Send to retry. You can also switch to \
                         Plain Gemini for a general answer that is not based on your PDFs."
            }
        return 500, {
            "error_type": "generation_error",
            "retryable": True,
            "error": "Quasar could not complete this request. Please try again, choose a \
                     different model in Settings, or switch to Plain Gemini for a general answer."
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
    }"""

if old_payload in content:
    content = content.replace(old_payload, new_payload, 1)
    print('Step 5: replaced _safe_error_payload')
else:
    print('Step 5: old_payload pattern not found completely')
    # Print what we have for _safe_error_payload
    import re
    m = re.search(r'def _safe_error_payload.*?return 500, \{', content, re.DOTALL)
    if m:
        print('Found _safe_error_payload (partial):', m.group()[:200])

# Write the modified content back
with open(filepath, 'w', encoding='utf-8') as f:
    f.write(content)
print('File written successfully')
