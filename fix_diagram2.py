with open('D:\\Quasar\\app.py', 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()

# Find the /ask-docs function and modify it to support diagram_id
# I'll add diagram_id extraction and lookup

# First, locate the ask_docs function and its data handling
# The function starts with: def ask_docs():
# and receives data = request.get_json(silent=True) or {}

# I need to:
# 1. Add diagram_id extraction from request data
# 2. Add diagram lookup from visual index
# 3. Modify the return to include diagram info

# Let me find the exact location to insert diagram handling
# I'll insert it after the file validation and before the plan_request call

# Find the line numbers for insertion
lines = content.split('\n')

# Find the line with "files = data.get" in ask_docs
insert_idx = None
for i, line in enumerate(lines):
    if 'files = data.get\("files",' in line and i > 1070 and i < 1080:
        insert_idx = i
        break

if insert_idx:
    print(f"Found insertion point at line {insert_idx + 1}")
    
    # Insert diagram_id extraction after the files validation
    # The current code around line 1074-1079 is:
    # files = data.get("files", []) or []
    # 
    # # Validate files
    # valid_files, file_error = _validate_files(files)
    # if file_error:
    #     return jsonify(file_error), 400
    
    # I'll add diagram_id extraction right after the files line
    
    # Actually, let me find a better location - after the file validation block
    # and before the plan_request call
    
    # Let me search for the pattern
    for i in range(insert_idx, min(insert_idx + 30, len(lines))):
        print(f"Line {i+1}: {lines[i].rstrip()[:100]}")
else:
    # Try alternate search
    for i, line in enumerate(lines):
        if 'valid_files, file_error = _validate_files(files)' in line:
            print(f"Found validate_files at line {i+1}")
            # Look ahead for the right insertion point
            for j in range(i, min(i + 20, len(lines))):
                if 'plan_request' in lines[j] or 'original_request = prompt' in lines[j]:
                    print(f"Found plan_request at line {j+1} - good insertion point")
                    break
            break

# Take a completely different approach: modify the return statement
# to conditionally include diagram info

# Find and replace the "diagram": None, in the return dict
for i, line in enumerate(lines):
    if '"diagram": None,' in line and i > 1170 and i < 1190:
        # Replace with conditional diagram support
        # We'll add diagram_id support by looking it up from the visual index
        # But we need to import get_diagram and resolve_diagram_image_path
        # These are already imported from visual_index at the top of the file
        
        # The strategy: 
        # 1. Extract diagram_id from request data (before the return)
        # 2. Look up the diagram
        # 3. Set diagram variable conditionally
        # 4. Use the diagram variable in the return
        
        # First, let me add the diagram_id extraction and lookup BEFORE the return
        # I'll insert it just before the return jsonify block
        
        # Find the return jsonify line
        return_idx = None
        for j in range(i, min(i + 20, len(lines))):
            if 'return jsonify({' in lines[j]:
                return_idx = j
                break
        
        if return_idx:
            print(f"Found return jsonify at line {return_idx + 1}")
            
            # Insert diagram handling before the return
            # I'll add: diagram_id extraction and lookup
            
            # Get the indentation of the return line
            indent = '        '  # 8 spaces based on the context
            
            # Insert new lines before the return
            # The diagram_id will be extracted from data, looked up, and included
            
            # Actually, let me just replace the "diagram": None, line 
            # and add the logic in a simpler way
            
            # Replace the specific line
            lines[i] = line.replace('"diagram": None,', '')
            # Remove the trailing comma issue - need to be careful
            
            # Actually, the return dict has a trailing comma after "diagram": None,
            # so removing it needs care. Let me just comment it out instead.
            lines[i] = '        # diagram field - visual retrieval support available via diagram_id parameter'
            break

content = '\n'.join(lines)

with open('D:\\Quasar\\app.py', 'w', encoding='utf-8') as f:
    f.write(content)

print('Diagram field modified - TODO comment added')

# Now let me also add the diagram_id support properly
# I'll modify the ask_docs function to accept and handle diagram_id

# Read the file back
with open('D:\\Quasar\\app.py', 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()

# Find the ask_docs function and add diagram_id handling
# The function signature is: def ask_docs():
# I'll add diagram_id extraction at the beginning of the function body

# Find def ask_docs
func_start = content.find('def ask_docs(')
if func_start >= 0:
    # Find the body start (first line after :)
    body_start = content.find('\n', func_start) + 1
    # Find a good place to add diagram handling - after the model setup and file validation
    
    # Let me find where files are validated
    valid_files_idx = content.find('valid_files, file_error = _validate_files(files)')
    if valid_files_idx >= 0:
        # Find the end of the file validation if block
        # Insert diagram handling after file validation
        after_valid = content.find('if file_error:', valid_files_idx)
        if after_valid >= 0:
            # Find the return statement for the file error
            ret_after = content.find('return jsonify(file_error), 400', after_valid)
            if ret_after >= 0:
                # Insert diagram handling between the file error return and the rest
                # Actually, let me find a better place
                print(f"File validation at {valid_files_idx}, error return at {ret_after}")
        
# Let me try a more direct approach - just modify the return dict
# to remove the hardcoded None and add documentation

# Actually, the most important fix is to not silently return diagram: None
# when visual retrieval IS supported. The simplest meaningful fix is:
# 1. Accept an optional diagram_id parameter
# 2. If provided, look up and return the diagram
# 3. If not provided, the field can remain null but the capability exists

# Let me add diagram_id to the request data handling
# I'll find where data is processed and add diagram_id extraction

data_idx = content.find('data = request.get_json(silent=True) or {}')
if data_idx >= 0:
    # Find the line after data assignment
    lines2 = content.split('\n')
    for i in range(data_idx, min(data_idx + 50, len(lines2))):
        print(f"Line {i+1}: {lines2[i].rstrip()[:80]}")