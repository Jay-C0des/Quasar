import json
import os
import shutil
import numpy as np

RENAMES = {
    "unit1_Semiconductor.pdf": "Unit1_Semiconductor.pdf",
    "unit1_semiconductor.pdf": "Unit1_Semiconductor.pdf",
}

# Backup first, so you can undo this
os.makedirs("index_backup", exist_ok=True)
shutil.copy("index/embeddings.npy", "index_backup/embeddings.npy")
shutil.copy("index/meta.json", "index_backup/meta.json")

vecs = np.load("index/embeddings.npy")
with open("index/meta.json", encoding="utf-8") as f:
    meta = json.load(f)

print("Before:", len(meta), "chunks")

keep, seen = [], set()
for i, m in enumerate(meta):
    m["source"] = RENAMES.get(m["source"], m["source"])
    key = (m["source"], m["page"], m["text"])
    if key in seen:
        continue          # same source, page and text already kept
    seen.add(key)
    keep.append(i)

print("After: ", len(keep), "chunks (removed", len(meta) - len(keep), "duplicates)")

np.save("index/embeddings.npy", vecs[keep])
with open("index/meta.json", "w", encoding="utf-8") as f:
    json.dump([meta[i] for i in keep], f, ensure_ascii=False)

print("Sources now:", sorted({meta[i]["source"] for i in keep}))
