with open(r'D:\Quasar\templates\index.html', 'rb') as f:
    data = f.read()

# Remove the populateThinkingLevels function - using \r\n line endings
old_js = b'function populateThinkingLevels(preferred) {\r\n    const sel = $("thinkingSelect");\r\n    if (!sel) return;\r\n    const spec = modelSpec($("modelSelect").value);\r\n    const levels = (spec && spec.thinking_levels) || [];\r\n    const fallback = (spec && spec.default_thinking_level) || null;\r\n    sel.innerHTML = "";\r\n    for (const level of levels) {\r\n        const opt = document.createElement("option");\r\n        opt.value = level;\r\n        opt.textContent = THINKING_LABELS[level] || level;\r\n        sel.appendChild(opt);\r\n    }\r\n    if (fallback) {\r\n        sel.value = fallback;\r\n    }\r\n    sel.disabled = false;\r\n}\r\n\r\nfunction buildThinking() {'

new_js = b'\r\n\r\nfunction buildThinking() {'

if old_js in data:
    data = data.replace(old_js, new_js)
    print('Removed populateThinkingLevels and updated buildThinking')
else:
    print('old_js not found in binary')
    # Try simpler approach - just remove the function
    idx = data.find(b'function populateThinkingLevels')
    if idx >= 0:
        # Find the end of the function (next function or end of file)
        idx_end = data.find(b'\r\n\r\nfunction ', idx + 1)
        if idx_end < 0:
            idx_end = data.find(b'\nfunction ', idx + 1)
        if idx_end < 0:
            idx_end = len(data)
        # Also check for just 'function ' at start of line
        data = data[:idx] + data[idx_end:]
        print('Removed populateThinkingLevels by slicing')
    else:
        print('Function not found')

# Check THINKING_LABELS references
if b'THINKING_LABELS' in data:
    count = data.count(b'THINKING_LABELS')
    print(f'THINKING_LABELS still referenced {count} times')
    
    # Remove the THINKING_LABELS definition if it's only used for the thinking UI
    # It's defined in model_registry, not in the template, so just leave it
else:
    print('THINKING_LABELS not found in file')

with open(r'D:\Quasar\templates\index.html', 'wb') as f:
    f.write(data)
print('HTML file updated (binary)')
