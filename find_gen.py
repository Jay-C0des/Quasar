with open(r'D:\Quasar\app.py', 'r', encoding='utf-8') as f:
    content = f.read()
idx = content.find('generation_start = time.perf_counter()')
print('Found at index:', idx)
if idx >= 0:
    print('Context:')
    print(repr(content[idx:idx+300]))
