with open('D:\\Quasar\\original_app.py', 'r', encoding='utf-8', errors='replace') as f:
    lines = f.readlines()
print("Looking for app.route in original...")
count = 0
for i, line in enumerate(lines, 1):
    if 'app.route' in line:
        count += 1
        print(f'Line {i}: {line.rstrip()[:80]}')
print(f"Total routes found: {count}")
"