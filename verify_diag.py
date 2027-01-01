with open('D:\\Quasar\\app.py', 'r', encoding='utf-8', errors='replace') as f:
    lines = f.readlines()
print("=== Lines 1077-1095 (ask-docs diagram handling) ===")
for i in range(1077, 1096):
    print(f"Line {i}: {lines[i-1].rstrip()}")

print("\n=== Lines 1173-1182 (ask-docs return dict) ===")
for i in range(1173, 1183):
    print(f"Line {i}: {lines[i-1].rstrip()}")
