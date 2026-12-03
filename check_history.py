import subprocess
import json

# Recover backup meta.json from git - use text mode
result = subprocess.run(
    ['git', 'show', '43378ce:index_backup/meta.json'],
    capture_output=True, text=True, cwd=r'D:\Development\GEMINI_API'
)
if result.stdout:
    try:
        data = json.loads(result.stdout)
        print(f"43378ce index_backup/meta.json chunks: {len(data)}")
        sources = set(m.get('source') for m in data)
        print(f"43378ce index_backup/meta.json sources: {sources}")
    except Exception as e:
        print(f"Error parsing meta.json: {e}")
        print(f"stdout first 500: {result.stdout[:500]}")
else:
    print(f"Error: {result.stderr}")

# Also check what the current index meta.json looks like compared to good commits
print()
print("=== Checking all historical meta.json versions ===")
result2 = subprocess.run(
    ['git', 'log', '--all', '--oneline', '-- index/meta.json'],
    capture_output=True, text=True, cwd=r'D:\Development\GEMINI_API'
)
print(result2.stdout)

# Show the content at each commit
for commit in ['0776896', '43378ce', 'f38e323', 'HEAD']:
    result3 = subprocess.run(
        ['git', 'show', f'{commit}:index/meta.json'],
        capture_output=True, text=True, cwd=r'D:\Development\GEMINI_API'
    )
    if result3.stdout:
        try:
            data3 = json.loads(result3.stdout)
            sources3 = set(m.get('source') for m in data3)
            print(f"\n{commit} meta.json: chunks={len(data3)}, sources={sources3}")
        except:
            print(f"\n{commit} meta.json: parse error")
    else:
        print(f"\n{commit}: no stdout")