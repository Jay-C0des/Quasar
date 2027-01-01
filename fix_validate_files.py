with open('D:\\Quasar\\app.py', 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()

# Fix _validate_files to return consistent 2-element tuples
# Current problem: returns ([], {"error": "...", "request_id": ...}, 400) - 3 elements
# Fix: return ([], {"error": "...", "request_id": ...}) - 2 elements, caller handles 400

# Replace the 3-element error returns with 2-element returns
# Line 326-329: too many files
content = content.replace(
    'return [], {\n            "error": f"Too many files attached. Maximum 5 files per request.",\n            "request_id": getattr(g, "request_id", None),\n        }, 400',
    'return [], {\n            "error": f"Too many files attached. Maximum 5 files per request.",\n            "request_id": getattr(g, "request_id", None),\n        }'
)

# Line 337-340: invalid structure
content = content.replace(
    'return [], {\n                "error": f"File {i} has invalid structure - must be a JSON object",\n                "request_id": getattr(g, "request_id", None),\n            }, 400',
    'return [], {\n                "error": f"File {i} has invalid structure - must be a JSON object",\n                "request_id": getattr(g, "request_id", None),\n            }'
)

# Line 347-350: missing fileData
content = content.replace(
    'return [], {\n                "error": f"File {i} missing \'fileData\' field",\n                "request_id": getattr(g, "request_id", None),\n            }, 400',
    'return [], {\n                "error": f"File {i} missing \'fileData\' field",\n                "request_id": getattr(g, "request_id", None),\n            }'
)

# Line 352-356: missing fileMime
content = content.replace(
    'return [], {\n                "error": f"File {i} missing \'fileMime\' field",\n                "request_id": getattr(g, "request_id", None),\n            }, 400',
    'return [], {\n                "error": f"File {i} missing \'fileMime\' field",\n                "request_id": getattr(g, "request_id", None),\n            }'
)

# Line 361-364: invalid base64
content = content.replace(
    'return [], {\n                "error": f"File {i} has invalid base64 encoding",\n                "request_id": getattr(g, "request_id", None),\n            }, 400',
    'return [], {\n                "error": f"File {i} has invalid base64 encoding",\n                "request_id": getattr(g, "request_id", None),\n            }'
)

# Line 371-374: file too large
content = content.replace(
    'return [], {\n                "error": f"File {i} too large: {decoded_size} bytes (max 8 MB)",\n                "request_id": getattr(g, "request_id", None),\n            }, 400',
    'return [], {\n                "error": f"File {i} too large: {decoded_size} bytes (max 8 MB)",\n                "request_id": getattr(g, "request_id", None),\n            }'
)

# Line 378-381: total size exceeded
content = content.replace(
    'return [], {\n                "error": f"Total decoded upload size exceeds limit: {total_decoded_size} bytes (max 20 MB)",\n                "request_id": getattr(g, "request_id", None),\n            }, 400',
    'return [], {\n                "error": f"Total decoded upload size exceeds limit: {total_decoded_size} bytes (max 20 MB)",\n                "request_id": getattr(g, "request_id", None),\n            }'
)

with open('D:\\Quasar\\app.py', 'w', encoding='utf-8') as f:
    f.write(content)

print("_validate_files fix applied - now returns consistent 2-element tuples")
