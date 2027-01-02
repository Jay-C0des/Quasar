with open(r'D:\Quasar\templates\index.html', 'r', encoding='utf-8') as f:
    content = f.read()

# Remove the thinkingBox HTML section (lines around 1016-1018)
# Find the thinkingBox div and remove it
old = '''                <div id="thinkingBox">
                    <label class="form-label text-secondary mb-1">Thinking \U0001f9e0</label>
                    <select class="form-select" id="thinkingSelect"></select>
                </div>

                <div id="styleBox" style="display:none">'''

new = '''                <div id="styleBox" style="display:none">'''

if old in content:
    content = content.replace(old, new)
    print('Removed thinkingBox HTML')
else:
    print('thinkingBox HTML not found - searching for alternative')
    # Try without the emoji
    old2 = '''                <div id="thinkingBox">
                    <label class="form-label text-secondary mb-1">Thinking</label>
                    <select class="form-select" id="thinkingSelect"></select>
                </div>

                <div id="styleBox" style="display:none">'''
    if old2 in content:
        content = content.replace(old2, new)
        print('Removed thinkingBox HTML (variant without emoji)')
    else:
        # Search for the thinkingBox div
        idx = content.find('<div id="thinkingBox"')
        if idx >= 0:
            print('Found thinkingBox at', idx)
            # Print context
            print('Context:', repr(content[idx:idx+150]))
        else:
            print('thinkingBox div not found')

# Also remove the JS function populateThinkingLevels
# Find and remove it
old_js = '''function populateThinkingLevels(preferred) {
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

new_js = '''// Thinking UI selector removed - thinking level is now internal only
function buildThinking() {'''

if old_js in content:
    content = content.replace(old_js, new_js)
    print('Removed populateThinkingLevels function')
else:
    print('populateThinkingLevels not found - checking for alternative')
    # Try to find and remove the function
    idx = content.find('function populateThinkingLevels')
    if idx >= 0:
        print('Found at', idx)
    else:
        print('Function not found')

# Remove the THINKING_LABELS reference if it's no longer needed
# Check if THINKING_LABELS is used elsewhere
if 'THINKING_LABELS' in content:
    print('THINKING_LABELS still referenced elsewhere in file')
else:
    print('THINKING_LABELS can be removed')

with open(r'D:\Quasar\templates\index.html', 'w', encoding='utf-8') as f:
    f.write(content)
print('HTML file updated')
