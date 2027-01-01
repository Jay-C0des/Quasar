with open('D:\\Quasar\\app.py', 'r', encoding='utf-8', errors='replace') as f:
    lines = f.readlines()
import re
routes = {}
for i, line in enumerate(lines, 1):
    stripped = line.strip()
    if 'app.route' in stripped:
        match = re.search(r'"(.*?)"', stripped)
        if match:
            path = match.group(1)
            if path not in routes:
                routes[path] = []
            routes[path].append(i)

for path, positions in routes.items():
    if len(positions) > 1:
        print(f'Duplicate {path} at lines {positions}')
