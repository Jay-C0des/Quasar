import os

with open(r'D:\Development\GEMINI_API\templates\index.html', 'r', encoding='utf-8') as f:
    content = f.read()

# 1. Update fetch headers to include X-Client-Build
old_headers = 'headers: { "Content-Type": "application/json" }'
new_headers = 'headers: { "Content-Type": "application/json", "X-Client-Build": (document.querySelector("meta[name=quasar-build]")?.content || "dev") }'
if old_headers in content:
    content = content.replace(old_headers, new_headers)
    print('Updated fetch headers')
else:
    print('Could not find fetch headers pattern')

# 2. Update friendlyRequestFailure to recognize more patterns
old_pattern = '    if (/failed to fetch|networkerror|network request failed/.test(detail)) {'
new_pattern = '    if (/load failed|failed to fetch|networkerror|network request failed|connection reset|connection timeout|request aborted|offline/.test(detail)) {'
if old_pattern in content:
    content = content.replace(old_pattern, new_pattern)
    print('Updated friendlyRequestFailure pattern')
else:
    print('Could not find friendlyRequestFailure pattern')

# 3. Add meta tag for build ID - find <head> and add after it
old_head = '<head>'
new_head = '<head>\n    <meta name="quasar-build" content="{{ build_id }}">'
if old_head in content:
    content = content.replace(old_head, new_head, 1)
    print('Added build meta tag')
else:
    print('Could not find head tag')

# Write back
with open(r'D:\Development\GEMINI_API\templates\index.html', 'w', encoding='utf-8') as f:
    f.write(content)
print('index.html updated')