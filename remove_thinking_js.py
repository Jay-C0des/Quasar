with open(r'D:\Quasar\templates\index.html', 'rb') as f:
    data = f.read()

# Remove the populateThinkingLevels function
old_js = b'''function populateThinkingLevels(preferred) {
    const sel = $("thinkingSelect");
    if (!sel) return;
    const spec = modelSpec($("modelSelect").value);
    const levels = (spec && spec.thinking_levels) || [];
    const fallback = (spec && spec.default_thinking_level) || null;
    sel.innerHTML = "";
    for (const level of levels) {
        const opt = document.createElement("option");
        opt.value = level;
        opt.textContent = THINKING_LABELS[level] || level;
        sel.appendChild(opt);
    }
    if (fallback) {
        sel.value = fallback;
    }
    sel.disabled = false;
}

function buildThinking() {'''

new_js = b'''// Thinking UI selector removed - thinking level is now internal only

function buildThinking() {'''

if old_js in data:
    data = data.replace(old_js, new_js)
    print('Removed populateThinkingLevels and updated buildThinking')
else:
    print('old_js not found in binary')
    # Try to find the function
    idx = data.find(b'function populateThinkingLevels')
    if idx >= 0:
        print('Found at', idx)
    else:
        print('Function not found')

# Also remove the THINKING_LABELS references if they're no longer used
# Check if THINKING_LABELS appears after our change
if b'THINKING_LABELS' in data:
    # Count occurrences
    count = data.count(b'THINKING_LABELS')
    print(f'THINKING_LABELS still referenced {count} times')
    
    # Try to remove THINKING_LABELS definition and usages
    # But only if not used elsewhere
else:
    print('THINKING_LABELS not found in file')

with open(r'D:\Quasar\templates\index.html', 'wb') as f:
    f.write(data)
print('HTML file updated (binary)')
