with open(r'D:\Quasar\templates\index.html', 'rb') as f:
    data = f.read()
# Search for the pattern where thinking is submitted
idx = 0
count = 0
while True:
    idx = data.find(b'thinking', idx)
    if idx < 0:
        break
    count += 1
    print(f'Occurrence {count} at {idx}: {repr(data[idx:idx+60])}')
    idx += 1
