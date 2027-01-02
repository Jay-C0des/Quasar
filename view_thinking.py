with open(r'D:\Quasar\templates\index.html', 'rb') as f:
    data = f.read()
idx = data.find(b'id="thinkingBox"')
print('Found at', idx)
print('Context:')
print(repr(data[idx:idx+300]))
