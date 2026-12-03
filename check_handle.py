with open(r'D:\Development\GEMINI_API\app.py', 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()
print('request_id in handle_error:', 'payload["request_id"]' in content)
idx = content.find('def handle_error')
print(content[idx:idx+400])