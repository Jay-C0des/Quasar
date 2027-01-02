with open('app.py', 'r', encoding='utf-8', errors='replace') as f:
    c = f.read()

# 1. _trim_rate_log bug
bug1 = 'return log[-_:RATE_LOG_MAX_ENTRIES:]' in c
fix1 = 'return log[-_RATE_LOG_MAX_ENTRIES:]' in c
print(f'1. _trim_rate_log bug present: {bug1}')
print(f'   _trim_rate_log fix present: {fix1}')

# 2. WINDOW bare references
lines = c.split('\n')
in_func = False
window_count = 0
for line in lines:
    if 'def is_rate_limited' in line:
        in_func = True
    if in_func:
        stripped = line.strip()
        if stripped == 'WINDOW':
            window_count += 1
        elif ' WINDOW ' in stripped:
            if 'RATE_WINDOW' not in stripped:
                window_count += 1
    if 'def _record_rate_limit' in line:
        in_func = False
print(f'2. Bare WINDOW in is_rate_limited: {window_count}')

# 3. Route checks
print(f'3. has sources: {"sources" in c}')
print(f'   has healthz: {"healthz" in c}')
print(f'   has _record_rate_limit: {"_record_rate_limit" in c}')
print(f'   has ask-docs: {"ask-docs" in c}')
print(f'   has page-image: {"page-image" in c}')
print(f'   has ask: {"ask" in c}')
print(f'   has version: {"version" in c}')
print(f'   has diagram: {"diagram" in c}')