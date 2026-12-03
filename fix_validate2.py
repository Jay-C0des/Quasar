import os

filepath = r'D:\Development\GEMINI_API\app.py'
with open(filepath, 'rb') as f:
    content = f.read()

# Insert _validate_index function after clean_history's return
# Line 110: '    return cleaned\r'
# Line 111: '\r' (blank)
# Line 112: '\r' (blank)  
# Line 113: 'def _safe_error_payload(error):\r'

# Find the exact position: after '    return cleaned\r\n\r\n'
insert_marker = b'    return cleaned\r\n\r\n'
replacement = b'    return cleaned\r\n\r\ndef _validate_index():\r\n    """Validate the text-index assets and return status dict.\r\n    Never exposes API keys, env vars or filesystem paths in its output."""\r\n'

if insert_marker in content:
    new_content = content.replace(insert_marker, replacement, 1)
    with open(filepath, 'wb') as f:
        f.write(new_content)
    print('Inserted _validate_index function')
else:
    print('Insert marker not found')
    # Try without the \r\n
    insert_marker2 = b'    return cleaned\n\n\n'
    if insert_marker2 in content:
        new_content2 = content.replace(insert_marker2, replacement, 1)
        with open(filepath, 'wb') as f:
            f.write(new_content2)
        print('Inserted _validate_index function (alt)')
    else:
        print('No marker found at all')