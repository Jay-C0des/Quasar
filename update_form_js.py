with open(r'D:\Quasar\templates\index.html', 'rb') as f:
    data = f.read()

# 1. Remove thinking from saveSettings
old_save = b'function saveSettings() {\r\n    lsSet(LS_SETTINGS, {\r\n        mode: $("modeSelect").value,\r\n        style: $("styleSelect").value,\r\n        model: $("modelSelect").value,\r\n        thinking: $("thinkingSelect") ? $("thinkingSelect").value : null,\r\n        source: $("sourceSelect").value,\r\n        custom: $("customText").value,\r\n        theme: document.body.dataset.theme || "dark",\r\n        accent: document.body.dataset.accent || "purple"\r\n    });\r\n}'

new_save = b'function saveSettings() {\r\n    lsSet(LS_SETTINGS, {\r\n        mode: $("modeSelect").value,\r\n        style: $("styleSelect").value,\r\n        model: $("modelSelect").value,\r\n        source: $("sourceSelect").value,\r\n        custom: $("customText").value,\r\n        theme: document.body.dataset.theme || "dark",\r\n        accent: document.body.dataset.accent || "purple"\r\n    });\r\n}'

if old_save in data:
    data = data.replace(old_save, new_save)
    print('Removed thinking from saveSettings')
else:
    print('saveSettings old string not found')
    # Try to find and fix manually
    idx = data.find(b'thinking: $("thinkingSelect") ? $("thinkingSelect").value : null,')
    if idx >= 0:
        print('Found thinking line at', idx)
    else:
        print(' thinking line not found')

# 2. Remove thinking from loadSettings
old_load = b'function loadSettings() {\r\n    const s = lsGet(LS_SETTINGS, {}) || {};\r\n\r\n    setSelect($("modeSelect"), s.mode);\r\n    setSelect($("styleSelect"), s.style);\r\n    setSelect($("modelSelect"), s.model);\r\n    // Populate thinking levels for the (possibly restored) model, then apply\r    // the saved level when the model still supports it.\r\n    populateThinkingLevels(s.thinking);\r\n    applyAppearance(s.theme || "dark", s.accent || "purple");\r\n'

new_load = b'function loadSettings() {\r\n    const s = lsGet(LS_SETTINGS, {}) || {};\r\n\r\n    setSelect($("modeSelect"), s.mode);\r\n    setSelect($("styleSelect"), s.style);\r\n    setSelect($("modelSelect"), s.model);\r\n    applyAppearance(s.theme || "dark", s.accent || "purple");\r\n'

if old_load in data:
    data = data.replace(old_load, new_load)
    print('Removed thinking population from loadSettings')
else:
    print('loadSettings old string not found')

# 3. Remove populateThinkingLevels call in model change handler
old_handler = b'populateThinkingLevels(null);\r\n        }\r\n        updateSettingsUI();\r\n        saveSettings();'

new_handler = b'\r\n        updateSettingsUI();\r\n        saveSettings();'

if old_handler in data:
    data = data.replace(old_handler, new_handler)
    print('Removed populateThinkingLevels(null) from model change handler')
else:
    print('Model change handler old string not found')
    # Try to find it
    idx = data.find(b'populateThinkingLevels(null)')
    if idx >= 0:
        print('Found populateThinkingLevels(null) at', idx)

# 4. Remove the populateThinkingLevels function entirely (already done earlier, but let's make sure)
# The function should already have been removed by the earlier slicing

with open(r'D:\Quasar\templates\index.html', 'wb') as f:
    f.write(data)
print('HTML form JS updated')
