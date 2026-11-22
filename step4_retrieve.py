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
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_state = {}

def _load_index():
    if "vecs" not in _state:
        vecs = np.load(os.path.join(BASE_DIR, "index", "embeddings.npy"))
        _state["vecs"] = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
        with open(os.path.join(BASE_DIR, "index", "meta.json"), encoding="utf-8") as f:
            _state["meta"] = json.load(f)
    return _state["vecs"], _state["meta"]

def embed_query(text):
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            http_options=types.HttpOptions(
                timeout=20000,
                retry_options=types.HttpRetryOptions(attempts=2),
            ),
        ),
    )
    return np.array(result.embeddings[0].values, dtype=np.float32)

def retrieve(question, k=TOP_K):
    vecs, meta = _load_index()
    q = embed_query(question)
    q = q / np.linalg.norm(q)
    sims = vecs @ q
    top = np.argsort(-sims)[:k]
    return [
        {
            "text": meta[i]["text"],
            "source": meta[i]["source"],
            "page": meta[i]["page"],
            "score": round(float(sims[i]), 4),
        }
        for i in top
    ]