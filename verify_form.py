with open(r'D:\Quasar\templates\index.html', 'rb') as f:
    data = f.read()

# Check saveSettings
idx = data.find(b'function saveSettings')
if idx >= 0:
    end = data.find(b'\r\n\r\nfunction ', idx + 1)
    if end < 0:
        end = len(data)
    print('saveSettings:')
    print(repr(data[idx:end]))

print()
print('---')

# Check model change handler context
idx2 = data.find(b'updateSettingsUI')
if idx2 >= 0:
    start = idx2 - 100
    end = idx2 + 300
    print('Context around updateSettingsUI:')
    print(repr(data[start:end]))"
