with open(r'D:\Quasar\ai_gateway.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()

# Find the _generate_original function
start_idx = None
end_idx = None
for i, line in enumerate(lines):
    if 'def _generate_original(' in line:
        start_idx = i
    if start_idx is not None and 'def _reserve_recovery_probe' in line:
        end_idx = i
        break

if start_idx is not None and end_idx is not None:
    print(f'Function starts at line {start_idx + 1}')
    print(f'Function ends at line {end_idx + 1} (before _reserve_recovery_probe)')
    # Remove lines start_idx to end_idx inclusive
    new_lines = lines[:start_idx] + lines[end_idx + 1:]
    with open(r'D:\Quasar\ai_gateway.py', 'w', encoding='utf-8') as f:
        f.writelines(new_lines)
    print('Removed _generate_original function')
else:
    print('Could not find function boundaries')
    if start_idx is None:
        print('  start_idx is None')
    if end_idx is None:
        print('  end_idx is None')
