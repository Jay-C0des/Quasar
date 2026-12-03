import subprocess
import json

# Recover backup meta.json from git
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
        print(f"Error parsing: {e}")
        print(f"stdout: {result.stdout[:200]}")
else:
    print(f"Error: {result.stderr}")

# Also check backup embeddings
print()
result2 = subprocess.run(
    ['git', 'show', '43378ce:index_backup/embeddings.npy'],
    capture_output=True, text=False, cwd=r'D:\Development\GEMINI_API'
)
if result2.stdout:
    import numpy as np
    vecs = np.load(result2.stdout) if False else None
    # Can't easily load from subprocess output, let me try a different approach
    print(f"43378ce index_backup/embeddings.npy: {len(result2.stdout)} bytes of output")
else:
    print(f"Error recovering embeddings: {result2.stderr}")