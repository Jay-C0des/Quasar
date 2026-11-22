import json
import os
import numpy as np
import chromadb

os.makedirs("index", exist_ok=True)
db = chromadb.PersistentClient(path="chroma_db")
col = db.get_collection(name="course_docs")
data = col.get(include=["embeddings", "documents", "metadatas"])

vecs = np.array(data["embeddings"], dtype=np.float32)
np.save("index/embeddings.npy", vecs)

meta = [
    {"text": d, "source": m["source"], "page": m["page"]}
    for d, m in zip(data["documents"], data["metadatas"])
]
with open("index/meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False)

print("Exported", len(meta), "chunks, vector size", vecs.shape[1])