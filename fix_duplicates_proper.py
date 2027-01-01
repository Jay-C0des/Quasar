with open('D:\\Quasar\\app.py', 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()

# The duplicate /healthz is at line 792 (was 793 before)
# I need to remove the second @app.route("/healthz") and the def healthz() that follows

lines = content.split('\n')

# Find the second @app.route("/healthz") and the def healthz
# From the check, line 792 is @app.route("/healthz") and line 793 has the error
# Let me find them

for i in range(788, 800):
    if i <= len(lines):
        print(f'Line {i}: {lines[i-1].rstrip()}')

# Remove the duplicate /healthz route and function
# The second @app.route is at some line, and the def healthz follows

# Let me just remove lines 791-794 (the route line and the function)
# But I need to know the exact lines

# Actually, let me take a different approach - reconstruct the file properly
# by removing all duplicate route/function pairs

# Find ALL duplicate routes and their function bodies
# The pattern is: @app.route("path") \n def function_name()

# For /sources: first at line 404, second at the new line 792 area
# For /healthz: first at line 409, second at the new line 792 area

# Let me just remove the second occurrence of each

# Remove the second /sources (was at the new line 788 area, but line numbers shifted)
# And the second /healthz

# Let me find and remove lines that are the duplicate routes and functions
# I'll search for "def sources" and "def healthz" and see which are duplicates

for i, line in enumerate(lines, 1):
    if 'def sources' in line or 'def healthz' in line:
        print(f'def found at line {i}: {line.rstrip()[:50]}')
