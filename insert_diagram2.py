with open('D:\\Quasar\\app.py', 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()

lines = content.split('\n')

# Find the line 'history = clean_history(data.get("history"))'
insert_idx = None
for i, line in enumerate(lines):
    if 'history = clean_history(data.get("history"))' in line and i > 1075 and i < 1090:
        insert_idx = i
        print(f"Found history line at {i + 1}")
        break

if insert_idx:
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
        f'{indent}        diagram = {{"id": diagram["id"], "path": diagram_info}}',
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
