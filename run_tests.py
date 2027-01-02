import subprocess
import sys

result = subprocess.run(
    [sys.executable, '-m', 'pytest', 'tests/test_latency_phase1.py', '-v'],
    cwd='D:\\Quasar',
    capture_output=True,
    text=True,
)
print('STDOUT:')
print(result.stdout)
print('STDERR:')
print(result.stderr)
print('Return code:', result.returncode)
