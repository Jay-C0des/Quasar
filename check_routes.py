with open('D:\\Quasar\\app.py', 'r', encoding='utf-8', errors='replace') as f:
    lines = f.readlines()
print("=== @app.route decorators with '/' ===")
for i, line in enumerate(lines, 1):
    stripped = line.strip()
    if 'app.route' in stripped and '"/' in stripped:
        print(f'Line {i}: {stripped}')

print("\n=== Checking if app imports OK ===")
import sys
sys.path.insert(0, 'D:\\Quasar')
try:
    from app import app
    print('app imports OK')
except Exception as e:
    print(f'app import error: {type(e).__name__}: {e}')
