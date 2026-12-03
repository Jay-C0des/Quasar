import hashlib
import os
import json
import numpy as np

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()

print("Visual index file hashes:")
visual_dir = r'D:\Development\GEMINI_API\visual_index'
for fname in ['visual_meta.json', 'manifest.json']:
    path = os.path.join(visual_dir, fname)
    if os.path.exists(path):
        h = sha256_file(path)
        size = os.path.getsize(path)
        print(f"  {fname}: sha256={h[:16]}..., size={size}")

# Check embeddings
emb_path = os.path.join(visual_dir, 'embeddings.npy')
if os.path.exists(emb_path):
    vecs = np.load(emb_path)
    print(f"  embeddings.npy: shape={vecs.shape}, dims={vecs.shape[1]}")

# Check visual meta count
meta_path = os.path.join(visual_dir, 'visual_meta.json')
if os.path.exists(meta_path):
    with open(meta_path, 'r') as f:
        meta = json.load(f)
    print(f"  visual_meta.json: {len(meta)} entries")
PYEOF