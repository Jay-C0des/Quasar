with open('D:\\Quasar\\app.py', 'r', encoding='utf-8', errors='replace') as f:
    lines = f.readlines()
# Find original_request = prompt in ask_docs
for i, line in enumerate(lines, 1):
    stripped = line.strip()
    if 'original_request = prompt' in stripped and i > 1070 and i < 1120:
        print(f"Line {i}: {stripped}")

# Also find where file validation error return is
for i, line in enumerate(lines, 1):
    stripped = line.strip()
    if 'return jsonify(file_error), 400' in stripped and i > 1070 and i < 1120:
        print(f"Line {i}: {stripped}")

# Find the file validation
for i, line in enumerate(lines, 1):
    stripped = line.strip()
    if 'valid_files, file_error = _validate_files(files)' in stripped and i > 1070 and i < 1100:
        print(f"Line {i}: {stripped}")
        # Print next 20 lines
        for j in range(i, min(i + 25, len(lines))):
            print(f"  Line {j+1}: {lines[j-1].rstrip()[:100]}")
