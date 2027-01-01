with open('D:\\Quasar\\app.py', 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()

checks = {
    'Dict import': 'from typing import Dict' in content,
    'List import': 'from typing import List' in content,
    'No status 44': '"page out of range", 44' not in content,
    'RATE_WINDOW present': 'RATE_WINDOW' in content,
}

# Check WINDOW in is_rate_limited
lines = content.split('\n')
window_uses = 0
in_function = False
for i, line in enumerate(lines, 1):
    if 'def is_rate_limited' in line:
        in_function = True
    if in_function and 'WINDOW' in line:
        window_uses += 1
    if 'def _record_rate_limit' in line:
        in_function = False

checks['No WINDOW in is_rate_limited'] = window_uses == 0

print('Fix verification:')
for k, v in checks.items():
    status = 'PASS' if v else 'FAIL'
    print(f'  {k}: {status}')

# Also run the import test
import sys
sys.path.insert(0, 'D:\\Quasar')
try:
    from app import app
    checks['App imports'] = True
    print('  App imports: PASS')
except Exception as e:
    print(f'  App imports: FAIL - {type(e).__name__}')

# Run AI gateway tests
import subprocess
result = subprocess.run(['python', '-m', 'pytest', 'tests/test_ai_gateway.py', '-v'],
                       capture_output=True, text=True, cwd='D:\\Quasar')
if 'passed' in result.stdout and '16 passed' in result.stdout:
    checks['AI gateway tests'] = True
    print('  AI gateway tests: PASS')
else:
    print('  AI gateway tests: FAIL')
