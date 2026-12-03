import os
import re

filepath = r'D:\Development\GEMINI_API\app.py'
with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()

# Check for healthz using regex
matches = re.findall(r'/healthz', content)
print('healthz occurrences:', len(matches))

# Check the function definition
if 'def healthz()' in content:
    print('def healthz() found')

# Check the @app.route decorator
m = re.search(r'@app\.route\("/healthz"\)', content)
if m:
    print('@app.route("/healthz") found')

# Check the key parts of the healthz function
checks = [
    'current_status = _validate_index()',
    'current_status["text_index"]',
    'visual_diagram_count',
]
for c in checks:
    if c in content:
        print(f'  contains: {c}')
    else:
        print(f'  missing: {c}')