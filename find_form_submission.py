with open(r'D:\Quasar\templates\index.html', 'rb') as f:
    data = f.read()

# Find the pattern: thinking: $("thinkingSelect").value
idx = data.find(b'thinking:')
positions = []
while idx >= 0:
    positions.append(idx)
    idx = data.find(b'thinking:', idx + 1)

print('All thinking: occurrences:')
for i, p in enumerate(positions):
    print(f'  {i+1}. At {p}: {repr(data[p:p+80])}')

# Also look at the context around line 69915 (from earlier search)
print()
print('Context around occurrence 7 (at 69915):')
if len(positions) > 6:
    p = positions[6]
    print(f'  At {p}: {repr(data[p-100:p+200])}')
