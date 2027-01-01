with open('D:\\Quasar\\app.py', 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()

lines = content.split('\n')

# Insert diagram handling after file validation (between line 1080 return and line 1082 history)
# The structure is:
# Line 1077: valid_files, file_error = _validate_files(files)
# Line 1078: (empty or indent)
# Line 1079: if file_error:
# Line 1080:     return jsonify(file_error), 400
# Line 1081: (blank)
# Line 1082: history = clean_history(data.get("history"))

# I need to insert after the if file_error: return block, i.e., after line 1080
# But since line 1080 is a return, the code after it only runs when no error.
# I'll insert right before line 1082 'history = clean_history(data.get("history"))'

# Find the line 'history = clean_history(data.get("history"))'
insert_idx = None
for i, line in enumerate(lines):
    if 'history = clean_history(data.get("history"))' in line and i > 1075 and i < 1090:
        insert_idx = i
        print(f"Found history line at {i + 1}")
        break

if insert_idx:
    # The line is at insert_idx (0-based), so the insertion point is before it
    # Get the indentation from the target line
    target = lines[insert_idx]
    # Determine indent
    if target.startswith('    '):
        indent = '    '
    elif target.startswith('\t'):
        indent = '\t'
    else:
        indent = ''
    
    # Insert diagram handling before the history line
    # The diagram_id comes from the request data
    # We look up the diagram from the visual index
    
    diagram_insertions = [
        f'{indent}# Visual diagram selection support',
        f'{indent}diagram_id = data.get("diagram_id")',
        f'{indent}diagram_info = None',
        f'{indent}if diagram_id:',
        f'{indent}    from visual_index import get_diagram, resolve_diagram_image_path',
        f'{indent}    diagram = get_diagram(diagram_id)',
        f'{indent}    if diagram and diagram.get("id"):',
        f'{indent}        diagram_info = resolve_diagram_image_path(diagram)',
        f'{indent}        if diagram_info and os.path.exists(diagram_info):',
        f'{indent}            diagram_path = diagram_info',
        f'{indent}    if diagram_info:',
        f'{indent}        diagram = {"id": diagram["id"], "path": diagram_info}',
        f'',
    ]
    
    for ins in reversed(diagram_insertions):
        lines.insert(insert_idx, ins)
    
    print(f"Inserted diagram handling before line {insert_idx + 1}")
else:
    print("Could not find insertion point")

content = '\n'.join(lines)

with open('D:\\Quasar\\app.py', 'w', encoding='utf-8') as f:
    f.write(content)

print('Diagram insertion complete')
