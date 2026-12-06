with open(r'D:\Development\GEMINI_API\app.py', 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()

marker = 'if __name__ == "__main__":'

diag_endpoint = '''# TEMPORARY DIAGNOSTIC ENDPOINT - Remove after debugging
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
            "org": data.get("org"),
        })
    except Exception as exc:
        print(f"[diag] egress error: {type(exc).__name__}", flush=True)
        return jsonify({"error": "network error"}), 502


'''

content = content.replace(marker, diag_endpoint + marker, 1)

with open(r'D:\Development\GEMINI_API\app.py', 'w', encoding='utf-8') as f:
    f.write(content)

print("Diagnostic endpoint added")