import re

with open('D:\\Quasar\\app.py', 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()

# Fix 1: _trim_rate_log bug - _: is undefined, should be _RATE_LOG_MAX_ENTRIES
content = content.replace(
    'return log[-_:RATE_LOG_MAX_ENTRIES:]',
    'return log[-_RATE_LOG_MAX_ENTRIES:]'
)

# Fix 2: Replace WINDOW with RATE_WINDOW in is_rate_limited function
# The function uses `WINDOW` but the defined variable is `RATE_WINDOW` at line 67
# We need to replace the usage of WINDOW inside is_rate_limited and _trim_rate_log
# but NOT the RATE_WINDOW = int(os.getenv(...)) at line 67

# Find and replace window_start = now - WINDOW in is_rate_limited
content = content.replace(
    'window_start = now - WINDOW',
    'window_start = now - RATE_WINDOW'
)

# Fix 3: Replace the 44 status code with 400
content = content.replace(
    'return "page out of range", 44',
    'return "page out of range", 400'
)

with open('D:\\Quasar\\app.py', 'w', encoding='utf-8') as f:
    f.write(content)

print('Fixes applied')