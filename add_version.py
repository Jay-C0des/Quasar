with open(r'D:\Development\GEMINI_API\app.py', 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()

# Add /version endpoint before if __name__ == "__main__":
version_endpoint = '''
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


'''

marker = 'if __name__ == "__main__":'
if marker in content:
    content = content.replace(marker, version_endpoint + marker, 1)
    print("Added /version endpoint")
else:
    print("Could not find __main__ marker")

with open(r'D:\Development\GEMINI_API\app.py', 'w', encoding='utf-8') as f:
    f.write(content)
print("app.py updated")