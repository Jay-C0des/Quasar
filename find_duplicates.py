with open('D:\\Quasar\\app.py', 'r', encoding='utf-8', errors='replace') as f:
    lines = f.readlines()
for i, line in enumerate(lines, 1):
    stripped = line.strip()
    if 'app.route' in stripped and '"/' in stripped:
        print(f'Line {i}: {stripped}')
