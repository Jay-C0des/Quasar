with open(r'D:\Development\GEMINI_API\app.py', 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()
marker = 'if __name__ == "__main__":'
idx = content.find(marker)
print(f'marker at: {idx}')
print(repr(content[idx-50:idx+50]))