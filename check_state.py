with open('D:\\Quasar\\app.py', 'r', encoding='utf-8', errors='replace') as f:
    lines = f.readlines()
print("=== Lines 1170-1195 (ask-docs diagram) ===")
for i in range(1170, 1196):
    print(f"Line {i}: {lines[i-1].rstrip()}")

print("\n=== Line 168 and 180 (is_rate_limited WINDOW) ===")
for i in range(165, 185):
    print(f"Line {i}: {lines[i-1].rstrip()}")

print("\n=== _validate_files return paths ===")
# Check the callers
for i, line in enumerate(lines, 1):
    if 'valid_files, file_error = _validate_files' in line:
        print(f"Line {i}: {line.rstrip()}")
    if 'file_error\\[0\\]' in line or 'file_error[0]' in line:
        print(f"Line {i}: {line.rstrip()}")
    if 'isinstance(file_error, tuple)' in line:
        print(f"Line {i}: {line.rstrip()}")
