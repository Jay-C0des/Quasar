with open(r'D:\Quasar\templates\index.html', 'rb') as f:
    data = f.read()
idx = data.find(b'thinking: \"thinkingSelect\"')
if idx >= 0:
    print('Found at', idx)
    print('Context:')
    print(repr(data[idx-50:idx+200]))
else:
    print('Not found')
    # Search for thinkingSelect in the form submission
    idx2 = data.find(b'thinkingSelect')
    print('thinkingSelect found at', idx2)
    if idx2 >= 0:
        print('Context:', repr(data[idx2:idx2+100]))
