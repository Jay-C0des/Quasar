with open('D:\\Quasar\\app.py', 'r', encoding='utf-8', errors='replace') as f:
    lines = f.readlines()
print("=== /ask endpoint diagram handling ===")
# Look for diagram in the ask response
for i, line in enumerate(lines, 1):
    if 'diagram' in line.lower() and i > 800 and i < 950:
        print(f'Line {i}: {line.rstrip()}')

print("\n=== /ask-docs endpoint diagram ===")
for i, line in enumerate(lines, 1):
    if 'diagram' in line.lower() and i > 1160 and i < 1195:
        print(f'Line {i}: {line.rstrip()}')

# Check if ask-docs has any diagram logic
print("\n=== /ask-docs full return dict ===")
for i, line in enumerate(lines, 1):
    if i >= 1174 and i <= 1189:
        print(f'Line {i}: {line.rstrip()}')
