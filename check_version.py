with open(r'D:\Development\GEMINI_API\app.py', 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()
print('/version' in content)
idx = content.find('@app.route("/version")')
print(f'found at: {idx}')
if idx >= 0:
    print(content[idx:idx+300])