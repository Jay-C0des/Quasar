import json
import numpy as np

# First, let me check what the correct state should be by looking at git history
# I already know from earlier that HEAD had 371 chunks from 6 PDFs

# Let me check the current state and what needs to be fixed
print("=== Current state ===")
with open('index/meta.json', 'r') as f:
    meta = json.load(f)
print(f"meta.json: {len(meta)} chunks, sources: {set(m.get('source') for m in meta)}")

with open('index/manifest.json', 'r') as f:
    manifest = json.load(f)
print(f"manifest.json: chunks={manifest.get('chunks')}, sources={manifest.get('sources')}")

vecs = np.load('index/embeddings.npy')
print(f"embeddings.npy: shape={vecs.shape}")

print()
print("=== Expected state (from Git history) ===")
print("HEAD had 371 chunks from all 6 PDFs")
print("The manifest already says 371 with correct 6 PDF sources")
print("The problem is meta.json and embeddings.npy were overwritten with bad data")

print()
print("=== Recovery plan ===")
print("1. Restore meta.json and embeddings.npy from Git HEAD")
print("2. Fix export_index.py to update manifest and validate data")
print("3. Fix ingest.py path issues")  
print("4. Verify retrieval works")