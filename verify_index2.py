import json
import numpy as np
import step4_retrieve as sr

# Check current meta.json with explicit utf-8
with open('index/meta.json', 'r', encoding='utf-8') as f:
    meta = json.load(f)
print(f'meta.json: {len(meta)} chunks')
sources = set(m.get('source') for m in meta)
print(f'Sources: {sources}')

# Check embeddings
vecs = np.load('index/embeddings.npy')
print(f'embeddings.npy: shape={vecs.shape}')

# Check _load_index
sr._state = {}  # Reset state
vecs2, meta2 = _load_index()
print(f'_load_index: vecs shape={vecs2.shape if vecs2 else None}, meta length={len(meta2) if meta2 else 0}')
print(f'Sources from _load_index: {sorted([m["source"] for m in meta2])}')

# Check manifest
with open('index/manifest.json', 'r', encoding='utf-8') as f:
    manifest = json.load(f)
print(f'manifest.json: chunks={manifest.get("chunks")}, model={manifest.get("embed_model")}, dims={manifest.get("dimensions")}')