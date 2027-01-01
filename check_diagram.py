with open('D:\\Quasar\\app.py', 'r', encoding='utf-8', errors='replace') as f:
    lines = f.readlines()
print("=== /ask endpoint diagram references ===")
for i, line in enumerate(lines, 1):
    if 'diagram' in line.lower() and i > 800 and i < 950:
        print(f'Line {i}: {line.rstrip()}')

print("\n=== /ask-docs endpoint ===")
for i, line in enumerate(lines, 1):
    if 'diagram' in line.lower() and i > 1160 and i < 1195:
        print(f'Line {i}: {line.rstrip()}')
