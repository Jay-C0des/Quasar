import os

filepath = r'D:\Development\GEMINI_API\app.py'
with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()

# Find clean_history return pattern and insert _validate_index after it
# The clean_history function ends with '    return cleaned'
# Then there are blank lines, then def client_ip()

# Let me find the exact position
import re
# Find 'def clean_history' and its return
m = re.search(r'def clean_history\(.*?\n    return cleaned', content, re.DOTALL)
if m:
    print('clean_history found at position:', m.start())
    # Find the 'def client_ip()' after it
    after = content[m.end():]
    client_ip_pos = after.find('def client_ip():')
    if client_ip_pos >= 0:
        print('def client_ip() found', client_ip_pos, 'chars after clean_history return')
        # Insert _validate_index between them
        insert_text = '''

def _validate_index():
    """Validate the text-index assets and return status dict.
    Never exposes API keys, env vars or filesystem paths in its output."""
'''
        # Insert before 'def client_ip()'
        new_content = content[:m.end()] + insert_text + content[m.end():]
        # Now remove the 'def client_ip()' from its original position and put it after _validate_index
        # Actually, let me just insert _validate_index before def client_ip()
        pattern2 = 'def client_ip():'
        if pattern2 in new_content:
            new_content = new_content.replace(pattern2, '' + insert_text + 'def client_ip():', 1)
            print('Inserted _validate_index before def client_ip()')
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(new_content)
        print('File updated')
else:
    print('Could not find clean_history')