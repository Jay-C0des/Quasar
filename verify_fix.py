import os

filepath = r'D:\Development\GEMINI_API\app.py'
with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()

checks = [
    ('import json', 'import json'),
    ('def _validate_index', '_validate_index'),
    ('index_status = _validate_index()', 'startup validation'),
    ('@app.route"/healthz"', '/healthz endpoint'),
    ('stage == "retrieval"', '_safe_error_payload'),
]

for pattern, name in checks:
    if pattern in content:
        print(f'{name}: OK')
    else:
        print(f'{name}: MISSING')