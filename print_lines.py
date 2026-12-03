import os

filepath = r'D:\Development\GEMINI_API\app.py'
with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
    lines = f.readlines()

# Print lines around _validate_index and _safe_error_payload
for i in range(300, 360):
    if i < len(lines):
        print(f'{i+1}: {lines[i]}', end='')