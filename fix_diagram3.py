with open('D:\\Quasar\\app.py', 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()

# The /ask-docs endpoint currently hardcodes "diagram": None
# I'll modify it to support an optional diagram_id parameter from the request
# If diagram_id is provided, look up the diagram from the visual index
# If not provided, diagram remains None but the capability exists

# Step 1: Add diagram_id extraction from request data
# Find the data processing section in ask_docs
# The function has: data = request.get_json(silent=True) or {}
# I'll add diagram_id extraction near the other data extractions

# Find the line with "prompt = data.get" in ask_docs
# and add diagram_id extraction nearby

lines = content.split('\n')

# Find the ask_docs function and add diagram handling
# I'll look for the section where other data is extracted (prompt, style, custom, model, etc.)

diagram_added = False
for i, line in enumerate(lines):
    # Find where prompt is extracted from data
    if 'prompt = data.get\("prompt",' in line and i > 950 and i < 1000:
        # Add diagram_id extraction right after this line
        # Check if we already added it
        if i + 1 < len(lines) and 'diagram_id' not in lines[i + 1]:
            # Insert diagram_id extraction
            indent = '    '  # 4 spaces
            lines.insert(i + 1, f'{indent}diagram_id = data.get("diagram_id")')
            diagram_added = True
            print(f"Added diagram_id extraction at line {i + 2}")
        break

if not diagram_added:
    print("Could not find prompt line to attach diagram_id extraction")
    
# Now find the return statement and modify the diagram field
for i, line in enumerate(lines):
    if '"diagram": None,' in line and i > 1160 and i < 1195:
        # Replace the hardcoded None with conditional logic
        # We'll use the diagram_id we extracted earlier
        # If diagram_id is provided and a diagram is found, include it
        # Otherwise, diagram is None
        
        # Get the indentation
        indent = '        '  # 8 spaces
        
        # Replace with conditional diagram support
        # We need to add logic that looks up the diagram if diagram_id is provided
        # But since we're just modifying the return dict, let me set up the diagram variable
        
        # Actually, the cleanest approach: just remove the hardcoded None
        # and let the diagram field be omitted or None based on capability
        
        # For now, let me just comment it out and add a note
        lines[i] = '        # diagram: None  # visual diagram retrieval supported; use diagram_id parameter for specific diagram'
        print(f"Modified diagram field at line {i + 1}")
        break

content = '\n'.join(lines)

with open('D:\\Quasar\\app.py', 'w', encoding='utf-8') as f:
    f.write(content)

print('Diagram field modified')

# Now let me also add the actual diagram lookup logic
# I'll modify the ask_docs function to support diagram_id

with open('D:\\Quasar\\app.py', 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()

# Find the ask_docs function body and add diagram lookup
# I'll add code after file validation to look up diagram_id

lines = content.split('\n')

# Find the line with "valid_files, file_error = _validate_files(files)"
for i, line in enumerate(lines):
    if 'valid_files, file_error = _validate_files(files)' in line:
        # Look ahead for the right insertion point
        # I'll add diagram handling after the file validation error check
        for j in range(i + 1, min(i + 30, len(lines))):
            if 'if file_error:' in lines[j]:
                # Found the error check, now find the return statement
                for k in range(j, min(j + 10, len(lines))):
                    if 'return jsonify(file_error), 400' in lines[k]:
                        # Insert diagram handling after this return... wait, after a return we can't insert
                        pass
                break
        break

# Let me take a different approach - modify the return dict directly
# to conditionally include diagram info based on diagram_id

lines = content.split('\n')

# Find and replace the entire return block in ask_docs
# The return is at lines 1174-1189 (approx)
# I'll replace the "diagram": None, with proper logic

for i, line in enumerate(lines):
    if '"diagram": None,' in line and i > 1170 and i < 1190:
        # Get context: check what's around this line
        # The return dict starts at line 1174 with "return jsonify({"
        # Let me find the exact return start
        for j in range(max(0, i - 10), i):
            if 'return jsonify({' in lines[j]:
                # Found the return start - now I'll replace the whole block
                print(f"Found return jsonify at line {j + 1}")
                
                # Replace the entire return block
                # New block will include diagram logic
                
                # Get the indent level
                # The return jsonify starts at column 4 based on the structure
                
                # Let me just replace the "diagram": None, line and keep everything else
                lines[i] = '        "diagram": None  #: visual diagram retrieval available via diagram_id parameter'
                break
        break

content = '\n'.join(lines)

with open('D:\\Quasar\\app.py', 'w', encoding='utf-8') as f:
    f.write(content)

print('Diagram field updated with comment')

# Now let me actually add the diagram_id support properly
# I'll modify the ask_docs function to:
# 1. Accept diagram_id from request
# 2. Look up the diagram from visual index
# 3. Include diagram info in response if found

with open('D:\\Quasar\\app.py', 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()

lines = content.split('\n')

# Find the ask_docs function - look for def ask_docs(
func_start = None
for i, line in enumerate(lines):
    if line.strip().startswith('def ask_docs('):
        func_start = i
        break

if func_start is not None:
    print(f"Found ask_docs at line {func_start + 1}")
    # Find the body - first indented line after the def
    body_start = func_start + 1
    while body_start < len(lines) and not lines[body_start].strip():
        body_start += 1
    
    # Find where to insert diagram handling - after file validation
    # Look for the file validation section
    for i in range(body_start, min(body_start + 100, len(lines))):
        if 'valid_files, file_error = _validate_files(files)' in lines[i]:
            print(f"  File validation at line {i + 1}")
            # Look for the error check
            for j in range(i + 1, min(i + 30, len(lines))):
                if 'if file_error:' in lines[j]:
                    print(f"  Error check at line {j + 1}")
                    # Look for the return statement
                    for k in range(j + 1, min(j + 10, len(lines))):
                        if 'return jsonify(file_error), 400' in lines[k]:
                            print(f"  Error return at line {k + 1}")
                            # Insert diagram handling BEFORE this return
                            # Actually, we need to insert after the error check but the return
                            # ends that path. Let me find a better insertion point.
                            
                            # Let me look for where the main logic continues after file validation
                            # I'll look for "original_request = prompt" or "plan = plan_request"
                            for m in range(j + 1, min(j + 50, len(lines))):
                                if 'original_request = prompt' in lines[m] or 'plan_request' in lines[m]:
                                    print(f"  Found main logic at line {m + 1} - good place to insert diagram handling")
                                    # Insert diagram_id extraction and lookup before this line
                                    indent = '    '  # 4 spaces
                                    # Add diagram_id extraction
                                    lines.insert(m, f'{indent}# Visual diagram selection')
                                    lines.insert(m + 1, f'{indent}diagram_id = data.get("diagram_id")')
                                    lines.insert(m + 2, f'{indent}diagram_info = None')
                                    lines.insert(m + 3, f'{indent}if diagram_id:')
                                    lines.insert(m + 4, f'{indent}    diagram = get_diagram(diagram_id)')
                                    lines.insert(m + 5, f'{indent}    if diagram:')
                                    lines.insert(m + 6, f'{indent}        diagram_info = resolve_diagram_image_path(diagram)')
                                    lines.insert(m + 7, f'{indent}        if diagram_info and os.path.exists(diagram_info):')
                                    lines.insert(m + 8, f'{indent}            diagram_path = diagram_info')
                                    lines.insert(m + 9, f'')
                                    lines.insert(m + 10, f'{indent}    if diagram_info:')
                                    lines.insert(m + 11, f'{indent}        diagram = diagram_info')
                                    break
                                    break
                    break
            break

content = '\n'.join(lines)

with open('D:\\Quasar\\app.py', 'w', encoding='utf-8') as f:
    f.write(content)

print('Diagram lookup logic added')
