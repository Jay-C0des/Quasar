import sys
sys.path.insert(0, 'D:\\Quasar')

with open('D:\\Quasar\\app.py', 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()

# Check imports
import_lines = [l.strip() for l in content.split('\n')[:15]]
print('Import lines:')
for l in import_lines:
    print(f'  {l}')

# Check for specific patterns
print()
print('\"page out of range\", 44 in content:', '"page out of range", 44' in content)
print('RATE_WINDOW in content:', 'RATE_WINDOW' in content)

# Check for WINDOW in is_rate_limited
lines = content.split('\n')
window_count = 0
in_func = False
for line in lines:
    if 'def is_rate_limited' in line:
        in_func = True
    if in_func and 'WINDOW' in line:
        window_count += 1
    if 'def _record_rate_limit' in line:
        in_func = False
print('WINDOW uses in is_rate_limited:', window_count)

# App import test
try:
    from app import app
    print('App imports: OK')
except Exception as e:
    print(f'App imports: ERROR - {e}')

# AI gateway tests
import subprocess
result = subprocess.run(
    ['python', '-m', 'pytest', 'tests/test_ai_gateway.py', '-v'],
    capture_output=True, text=True, cwd='D:\\Quasar')
print('AI gateway tests:', '16 passed' in result.stdout)
