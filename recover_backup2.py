import subprocess
import json
import numpy as np

# Recover backup meta.json from git - use bytes
result = subprocess.run(
    ['git', 'show', '43378ce:index_backup/meta.json'],
    capture_output=True, binary=True, cwd=r'D:\Development\GEMINI_API'
)
if result.stdout:
    try:
        data = json.loads(result.stdout.decode('utf-8'))
        print(f"43378ce index_backup/meta.json chunks: {len(data)}")
        sources = set(m.get('source') for m in data)
        print(f"43378ce index_backup/meta.json sources: {sources}")
    except Exception as e:
        print(f"Error parsing meta.json: {e}")
        print(f"stdout first 200: {result.stdout[:200]}")
else:
    print(f"Error: {result.stderr}")

# Also check the current index embeddings
print()
print("=== Current index embeddings shape ===")
vecs = np.load('index/embeddings.npy')
print(f"Shape: {vecs.shape}")

print()
print("=== Current index meta.json ===")
with open('index/meta.json', 'r') as f:
    meta = json.load(f)
print(f"Chunks: {len(meta)}")
sources = set(m.get('source') for m in meta)
print(f"Sources: {sources}")

print()
print("=== Current manifest ===")
with open('index/manifest.json', 'r') as f:
    manifest = json.load(f)
print(f"Chunks: {manifest.get('chunks')}")
print(f"Sources: {manifest.get('sources')}")