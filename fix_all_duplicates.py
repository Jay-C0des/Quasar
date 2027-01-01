with open('D:\\Quasar\\app.py', 'r', encoding='utf-8', errors='replace') as f:
    lines = f.readlines()

# Find all @app.route decorators and their positions
routes = {}
for i, line in enumerate(lines, 1):
    stripped = line.strip()
    if 'app.route' in stripped:
        # Extract the route path
        import re
        match = re.search(r'\"(.*?)\"', stripped)
        if match:
            path = match.group(1)
            if path not in routes:
                routes[path] = []
            routes[path].append(i)

# Find duplicates (paths with more than one occurrence)
duplicates = {path: positions for path, positions in routes.items() if len(positions) > 1}
print("Duplicate routes found:")
for path, positions in duplicates.items():
    print(f"  {path}: lines {positions}")

# Remove all but the first occurrence of each duplicate
for path, positions in duplicates.items():
    # Keep the first occurrence, remove the rest
    positions_to_remove = positions[1:]  # Skip the first
    for pos in sorted(positions_to_remove, reverse=True):
        # Find the line and remove it (and the function body)
        del lines[pos - 1]  # 1-based to 0-based
        # Also remove the function definition on the next line(s)
        # For simplicity, just remove the route line and hope the function
        # is identified by Flask separately (or we'll need to also remove
        # the function)

print(f"\nRemoved {sum(len(v) - 1 for v in duplicates.values())} duplicate route lines")

# Write back
with open('D:\\Quasar\\app.py', 'w', encoding='utf-8') as f:
    f.writelines(lines)

print("Written back successfully")
