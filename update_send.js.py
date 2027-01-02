with open(r'D:\Quasar\templates\index.html', 'rb') as f:
    data = f.read()

# Find and replace the thinkingLevel line in send() function
# The line is: const thinkingLevel = $("thinkingSelect") ? $("thinkingSelect").value : null;
# Replace with a default thinking level

old_line = b'    const thinkingLevel = $("thinkingSelect") ? $("thinkingSelect").value : null;'

new_line = b'    # Thinking UI removed - use default MEDIUM level for SDK compatibility\n    const thinkingLevel = "MEDIUM";'

if old_line in data:
    data = data.replace(old_line, new_line)
    print('Updated thinkingLevel in send() function')
else:
    print('old_line not found - trying alternative')
    # Try to find thinkingLevel assignment
    idx = data.find(b'const thinkingLevel')
    if idx >= 0:
        print('Found thinkingLevel at', idx)
        print('Context:', repr(data[idx:idx+80]))
    else:
        print('thinkingLevel not found')

# Also remove the thinking_level from the JSON body if it's now always MEDIUM
# Actually, we keep it since the backend expects it

with open(r'D:\Quasar\templates\index.html', 'wb') as f:
    f.write(data)
print('HTML send function updated')
