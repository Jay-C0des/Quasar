import subprocess
import json

# Show all commits that touched index/meta.json
print("=== Git log with -p for index/meta.json ===")
result = subprocess.run(
    ['git', 'log', '--all', '-p', '-- index/meta.json'],
    capture_output=True, text=True, cwd=r'D:\Development\GEMINI_API'
)
# Just show the first few chunks of output
lines = result.stdout.split('\n')
for i, line in enumerate(lines[:50]):
    print(f"{i}: {line}")

print(f"\n... total lines: {len(lines)}")

# Check what changed in the most recent commits
print("\n=== Checking recent commits that modified meta.json ===")
result2 = subprocess.run(
    ['git', 'log', '--all', '--oneline', '-- index/meta.json'],
    capture_output=True, text=True, cwd=r'D:\Development\GEMINI_API'
)
print(result2.stdout[:500] if result2.stdout else "No output")