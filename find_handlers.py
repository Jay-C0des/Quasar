with open(r'D:\Quasar\templates\index.html', 'rb') as f:
    data = f.read()

# Find the model change handler
idx = data.find(b'thinking levels for the newly selected model')
if idx >= 0:
    print('Found model change handler at', idx)
    print('Context:')
    print(repr(data[idx:idx+500]))
else:
    print('Not found with that pattern')
    # Try alternative
    idx2 = data.find(b'Repopulate the thinking levels')
    if idx2 >= 0:
        print('Found at', idx2)
        print('Context:', repr(data[idx2:idx2+500]))
    else:
        print('Alternative not found either')

# Also find saveSettings
idx3 = data.find(b'function saveSettings')
if idx3 >= 0:
    print('saveSettings at', idx3)
    print('Context (first 300):', repr(data[idx3:idx3+300]))

# And loadSettings
idx4 = data.find(b'function loadSettings')
if idx4 >= 0:
    print('loadSettings at', idx4)
    print('Context (first 300):', repr(data[idx4:idx4+300]))
