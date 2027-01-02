with open(r'D:\Quasar\ai_gateway.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()
    for i, line in enumerate(lines):
        if 'def generate(' in line:
            print(f'Line {i+1}: {line.rstrip()[:60]}')
