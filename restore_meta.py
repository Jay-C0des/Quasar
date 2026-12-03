import subprocess
import sys

# Use git cat-file to read the blob content directly
# First, get the blob hash for index/meta.json at HEAD
result1 = subprocess.run(
    ['git', 'rev-parse', 'HEAD:index:meta.json'],
    capture_output=True, text=True, cwd=r'D:\Development\GEMINI_API'
)
print(f"meta.json blob hash: {result1.stdout.strip() if result1.stdout else 'error'}")

# Get the content using cat-file
result2 = subprocess.run(
    ['git', 'cat-file', 'blob', result1.stdout.strip()] if result1.stdout else None,
    capture_output=True, text=True, cwd=r'D:\Development\GEMINI_API'
)
if result2.returncode == 0 and result2.stdout:
    try:
        meta = json.loads(result2.stdout)
        with open('index/meta.json', 'w', encoding='utf-8') as f:
            json.dump(meta, f, ensure_ascii=False)
        print(f"Restored meta.json: {len(meta)} chunks")
        print(f"Sources: {set(m.get('source') for m in meta)}")
    except Exception as e:
        print(f"Error parsing meta.json: {e}")
        print(f"Raw content first 200: {result2.stdout[:200]}")
else:
    print(f"cat-file error: {result2.stderr}")