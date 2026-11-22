import json
import os
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

EMBED_MODEL = "gemini-embedding-001"
TOP_K = 6

_vecs = np.load("index/embeddings.npy")
_vecs = _vecs / np.linalg.norm(_vecs, axis=1, keepdims=True)
with open("index/meta.json", encoding="utf-8") as f:
    _meta = json.load(f)

def embed_query(text):
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=text,
        config=types.EmbedContentConfig(http_options=types.HttpOptions(timeout=20000)),
    )
    return np.array(result.embeddings[0].values, dtype=np.float32)

def retrieve(question, k=TOP_K):
    q = embed_query(question)
    q = q / np.linalg.norm(q)
    sims = _vecs @ q
    top = np.argsort(-sims)[:k]
    return [
        {
            "text": _meta[i]["text"],
            "source": _meta[i]["source"],
            "page": _meta[i]["page"],
            "score": round(float(sims[i]), 4),
        }
        for i in top
    ]