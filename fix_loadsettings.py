with open(r'D:\Quasar\templates\index.html', 'rb') as f:
    data = f.read()

# Remove the populateThinkingLevels line and its comment from loadSettings
old = b'    // Populate thinking levels for the (possibly restored) model, then apply\r\n    // the saved level when the model still supports it.\r\n    populateThinkingLevels(s.thinking);\r\n'

new = b''

if old in data:
    data = data.replace(old, new)
    print('Removed thinking population lines from loadSettings')
else:
    print('old not found - trying alternative')
    # Try just removing the populateThinkingLevels line
    old2 = b'    populateThinkingLevels(s.thinking);\r\n'
    if old2 in data:
        data = data.replace(old2, new)
        print('Removed populateThinkingLevels line from loadSettings')
    else:
        print('Alternative not found either')

with open(r'D:\Quasar\templates\index.html', 'wb') as f:
    f.write(data)
print('HTML file updated')
