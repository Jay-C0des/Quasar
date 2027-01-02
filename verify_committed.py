with open('D:\\tmp\\committed_app.py', 'r', encoding='utf-8', errors='replace') as f:
    c = f.read()

# 1. _trim_rate_log
idx = c.find('def _trim_rate_log')
if idx >= 0:
    rest = c[idx:]
    if 'return log[-_:RATE_LOG_MAX_ENTRIES:]' in rest:
        print('BUG: _trim_rate_log still has _:RATE_LOG_MAX_ENTRIES')
    elif 'return log[-_RATE_LOG_MAX_ENTRIES:]' in rest:
        print('FIX: _trim_rate_log correctly uses _RATE_LOG_MAX_ENTRIES')
    else:
        print('Could not find _trim_rate_log return')

# 2. WINDOW vs RATE_WINDOW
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
        elif ' WINDOW ' in stripped and 'RATE_WINDOW' not in stripped:
            window_count += 1
    if 'def _record_rate_limit' in line:
        in_func = False

print(f'Bare WINDOW references in is_rate_limited: {window_count}')

# 3. /, /sources, /healthz routes
print(f'has / route: {"/\" in c}')
print(f'has /sources route: {"'sources"' in c}')
print(f'has /healthz route: {"'healthz"' in c}')

# 4. _record_rate_limit
print(f'_record_rate_limit exists: {"_record_rate_limit" in c}')