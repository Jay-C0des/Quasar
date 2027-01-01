with open('D:\\Quasar\\app.py', 'r', encoding='utf-8', errors='replace') as f:
    lines = f.readlines()
print("=== Full ask_docs function (lines 980-1200) ===")
for i in range(980, min(1200, len(lines))):
    print(f"Line {i}: {lines[i-1].rstrip()}")
