with open('D:\\Quasar\\app.py', 'r', encoding='utf-8', errors='replace') as f:
    lines = f.readlines()

# Remove the duplicate home at lines 786-797 (1-based)
# That's indices 785-796 (0-based) - 12 lines
del lines[785:797]

# Write back
with open('D:\\Quasar\\app.py', 'w', encoding='utf-8') as f:
    f.writelines(lines)

print('Duplicate removed successfully')
