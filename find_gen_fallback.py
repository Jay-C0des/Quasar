with open(r'D:\Quasar\ai_gateway.py', 'r', encoding='utf-8') as f:
    content = f.read()
idx = content.find('def generate')
# Find the second 'def generate'
idx2 = content.find('def generate', idx+1)
if idx2 >= 0:
    print(content[idx2:idx2+3000])
else:
    print("Second generate not found, showing first one")
    print(content[idx:idx+3000])
