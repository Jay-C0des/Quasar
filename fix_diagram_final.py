with open('D:\\Quasar\\app.py', 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()

lines = content.split('\n')

# Find the diagram line in ask_docs and add actual functionality
# Line 1178 currently has: "diagram": None  # TODO: add diagram_id support
# I'll replace it with proper diagram_id support

# First, let me find where to add the diagram_id extraction and lookup
# I'll add it in the ask_docs function body, after the file validation

# Find the ask_docs function
for i, line in enumerate(lines):
    if line.strip() == 'def ask_docs(':
        print(f"Found ask_docs at line {i + 1}")
        # Find the function body
        body_start = i + 1
        while body_start < len(lines) and not lines[body_start].strip():
            body_start += 1
        
        # Find a good place to add diagram handling - after file validation
        # Look for "valid_files, file_error = _validate_files(files)"
        for j in range(body_start, min(body_start + 100, len(lines))):
            if 'valid_files, file_error = _validate_files(files)' in lines[j]:
                print(f"  File validation at line {j + 1}")
                # Look for the error check
                for k in range(j + 1, min(j + 30, len(lines))):
                    if 'if file_error:' in lines[k]:
                        print(f"  Error check at line {k + 1}")
                        # Look for the return statement for the error
                        for l in range(k + 1, min(k + 10, len(lines))):
                            if 'return jsonify(file_error), 400' in lines[l]:
                                print(f"  Error return at line {l + 1}")
                                # Now I need to find where the main logic continues
                                # After the file error return, the function should continue
                                # Let me find the "original_request = prompt" or "plan_request" line
                                for m in range(l + 1, min(l + 80, len(lines))):
                                    if 'original_request = prompt' in lines[m]:
                                        print(f"  Main logic at line {m + 1}")
                                        # Insert diagram handling BEFORE original_request = prompt
                                        # Add diagram_id extraction and lookup
                                        
                                        # Get the indentation of the target line
                                        target_line = lines[m]
                                        # Check if it starts with indent
                                        indent = '    '  # default 4 spaces
                                        if target_line.startswith('    '):
                                            indent = target_line[:4]
                                        elif target_line.startswith('\t'):
                                            indent = '\t'
                                        
                                        # Insert diagram_id extraction and lookup before original_request = prompt
                                        lines.insert(m, f'{indent}# Visual diagram selection')
                                        lines.insert(m + 1, f'{indent}diagram_id = data.get("diagram_id")')
                                        lines.insert(m + 2, f'{indent}diagram_info = None')
                                        lines.insert(m + 3, f'{indent}if diagram_id:')
                                        lines.insert(m + 4, f'{indent}    diagram = get_diagram(diagram_id)')
                                        lines.insert(m + 5, f'{indent}    if diagram and diagram.get("id"):')
                                        lines.insert(m + 6, f'{indent}        diagram_info = resolve_diagram_image_path(diagram)')
                                        lines.insert(m + 7, f'{indent}        if diagram_info and os.path.exists(diagram_info):')
                                        lines.insert(m + 8, f'{indent}            diagram_path = diagram_info')
                                        lines.insert(m + 9, f'')
                                        lines.insert(m + 10, f'{indent}    if diagram_info:')
                                        lines.insert(m + 11, f'{indent}        diagram = {"id": diagram["id"], "path": diagram_info}')
                                        break
                                break
                break
        break

# Now fix the "diagram": None line in the return dict
for i, line in enumerate(lines):
    if '"diagram": None  # TODO' in line:
        # Replace with reference to the diagram variable we'll set
        lines[i] = '        "diagram": diagram if isinstance(diagram, dict) else None,'
        print(f"Modified diagram field at line {i + 1}")
        break

content = '\n'.join(lines)

with open('D:\\Quasar\\app.py', 'w', encoding='utf-8') as f:
    f.write(content)

print('Diagram fix applied')

# Now verify the changes
with open('D:\\Quasar\\app.py', 'r', encoding='utf-8', errors='replace') as f:
    lines = f.readlines()

print("\n=== Verify diagram field ===")
for i in range(1173, 1192):
    print(f"Line {i}: {lines[i-1].rstrip()}")

print("\n=== Verify diagram handling insertion ===")
# Find the inserted lines
for i, line in enumerate(lines):
    if 'diagram_id = data.get' in line:
        print(f"Line {i + 1}: {line.rstrip()}")
    if 'diagram = get_diagram' in line:
        print(f"Line {i + 1}: {line.rstrip()}")
    if 'diagram_info = resolve_diagram_image_path' in line:
        print(f"Line {i + 1}: {line.rstrip()}")
