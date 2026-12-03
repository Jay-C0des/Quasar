import subprocess
import json

# Try an alternative: use git python to get the file
import os

# Read the meta.json directly from the git object
# Use git rev-parse to get the full hash
result = subprocess.run(
    ['git', 'rev-parse', 'HEAD'],
    capture_output=True, text=True, cwd=r'D:\Development\GEMINI_API'
)
head_hash = result.stdout.strip()
print(f"HEAD hash: {head_hash}")

# Try to read the meta.json using the hash
result2 = subprocess.run(
    ['git', 'cat-file', '-p', f'{head_hash}:index/meta.json'],
    capture_output=True, text=True, cwd=r'D:\Development\GEMINI_API'
)
print(f"cat-file stdout length: {len(result2.stdout) if result2.stdout else 0}")
print(f"cat-file stderr: {result2.stderr[:200] if result2.stderr else 'empty'}")

if result2.stdout:
    try:
        meta = json.loads(result2.stdout)
        with open('index/meta.json', 'w', encoding='utf-8') as f:
            json.dump(meta, f, ensure_ascii=False)
        print(f"Restored meta.json: {len(meta)} chunks")
        print(f"Sources: {set(m.get('source') for m in meta)}")
    except Exception as e:
        print(f"Error parsing: {e}")
        print(f"Raw first 300: {result2.stdout[:300]}")