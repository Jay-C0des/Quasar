with open(r'D:\Quasar\step5_generate.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()
    for i in range(696, 730):
        print(f'{i+1}: {lines[i][:100]}')
