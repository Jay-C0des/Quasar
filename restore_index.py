import subprocess
import json
import numpy as np

# Restore meta.json from HEAD
result = subprocess.run(
    ['git', 'show', 'HEAD:index/meta.json'],
    capture_output=True, text=True, cwd=r'D:\Development\GEMINI_API'
)
if result.stdout:
    try:
        data = json.loads(result.stdout)
        with open('index/meta.json', 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False)
        print(f"Restored meta.json: {len(data)} chunks")
    except Exception as e:
        print(f"Error restoring meta.json: {e}")

# Restore embeddings.npy from HEAD - need binary via separate call
result2 = subprocess.run(
    ['git', 'show', 'HEAD:index/embeddings.npy'],
    capture_output=True, cwd=r'D:\Development\GEMINI_API'
)
if result2.stdout:
    with open('index/embeddings.npy', 'wb') as f:
        f.write(result2.stdout)
    vecs = np.load('index/embeddings.npy')
    print(f"Restored embeddings.npy: shape={vecs.shape}")
else:
    print(f"Error restoring embeddings: {result2.stderr}")

# Verify the manifest is correct
with open('index/manifest.json', 'r') as f:
    manifest = json.load(f)
print(f"manifest.json: chunks={manifest.get('chunks')}, embed_model={manifest.get('embed_model')}, dims={manifest.get('dimensions')}")

# Now verify _load_index works
import step4_retrieve as sr
vecs2, meta2 = sr._load_index()
print(f"_load_index: vecs shape={vecs2.shape if vecs2 else None}, meta length={len(meta2) if meta2 else 0}")
print(f"Sources: {sorted({m['source'] for m in meta2})}")