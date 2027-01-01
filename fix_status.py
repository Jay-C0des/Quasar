with open('D:\\Quasar\\app.py', 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()

# Replace the specific line
content = content.replace(
    '            return \"page out of range\", 44',
    '            return \"page out of range\", 400'
)

with open('D:\\Quasar\\app.py', 'w', encoding='utf-8') as f:
    f.write(content)

print('Status code fixed')
