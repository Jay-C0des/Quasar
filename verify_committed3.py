with open('D:\\tmp\\committed_app.py', 'r', encoding='utf-8', errors='replace') as f:
    c = f.read()

# 1. _trim_rate_log
idx = c.find('def _trim_rate_log')
if idx >= 0:
    rest = c[idx:]
    bug_string = 'return log[-_:RATE_LOG_MAX_ENTRIES:]'
    fix_string = 'return log[-_RATE_LOG_MAX_ENTRIES:]'
    if bug_string in rest:
        print('BUG 1: _trim_rate_log still has _:RATE_LOG_MAX_ENTRIES')
    elif fix_string in rest:
        print('FIX 1: _trim_rate_log correctly uses _RATE_LOG_MAX_ENTRIES')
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
        elif len(stripped) > 0 and ' WINDOW ' in stripped:
            if 'RATE_WINDOW' not in stripped:
                window_count += 1
    if 'def _record_rate_limit' in line:
        in_func = False

print(f'Bare WINDOW references in is_rate_limited: {window_count}')

# 3. Route checks - just print presence of key strings
print(f'has sources: {"sources" in c}')
print(f'has healthz: {"healthz" in c}')
print(f'_record_rate_limit: {"_record_rate_limit" in c}')
print(f'ask_docs: {"ask-docs" in c}')
print(f'page-image: {"page-image" in c}')
print(f'ask: {"ask" in c}')
print(f'version: {"version" in c}')