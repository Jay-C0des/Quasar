import json
import os
import re
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

EMBED_MODEL = "gemini-embedding-001"
TOP_K = 6          # chunks for a single-topic question
PER_TOPIC = 3      # chunks per query when the question has several topics
MAX_CHUNKS = 9     # cap for the prompt size
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_state = {}

def _load_index():
    if "vecs" not in _state:
        vecs = np.load(os.path.join(BASE_DIR, "index", "embeddings.npy"))
        _state["vecs"] = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
        with open(os.path.join(BASE_DIR, "index", "meta.json"), encoding="utf-8") as f:
            _state["meta"] = json.load(f)
    return _state["vecs"], _state["meta"]

def list_sources():
    _, meta = _load_index()
    return sorted({m["source"] for m in meta})

def split_topics(question):
    parts = re.split(
        r"\s*(?:,|;|&|\band\b|\bvs\.?\b|\bversus\b|\bcompare\b|\bwith\b)\s*",
        question,
        flags=re.IGNORECASE,
    )
    parts = [p.strip() for p in parts if len(p.strip()) > 3]
    return parts[:3] if len(parts) > 1 else []

def embed_queries(texts):
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            http_options=types.HttpOptions(
                timeout=20000,
                retry_options=types.HttpRetryOptions(attempts=2),
            ),
        ),
    )
    return [np.array(e.values, dtype=np.float32) for e in result.embeddings]

def retrieve(question, k=TOP_K, queries=None, source=None,
             per_topic=PER_TOPIC, max_chunks=MAX_CHUNKS):
    vecs, meta = _load_index()

    if queries:                          # rewritten queries from the router
        search_queries = queries[:3]
        multi = len(search_queries) > 1
    else:                                # old behaviour (router unavailable)
        topics = split_topics(question)
        search_queries = [question] + topics
        multi = bool(topics)

    mask = None
    if source:
        mask = np.array([m["source"] == source for m in meta])
        if not mask.any():
            mask = None

    embeddings = embed_queries(search_queries)

    per_query = per_topic if multi else k
    ranked = []
    for q in embeddings:
        q = q / np.linalg.norm(q)
        sims = vecs @ q
        if mask is not None:
            sims = np.where(mask, sims, -1.0)
        top = np.argsort(-sims)[:per_query]
        if mask is not None:
            top = [i for i in top if mask[i]]
        ranked.append([(int(i), float(sims[i])) for i in top])

    # Round-robin so every topic gets a fair share of the chunks
    chosen, seen = [], set()
    for rank in range(per_query):
        for results in ranked:
            if rank < len(results):
                idx, score = results[rank]
                if idx not in seen:
                    seen.add(idx)
                    chosen.append((idx, score))
    limit = max_chunks if multi else k
    chosen = chosen[:limit]

    return [
        {
            "text": meta[i]["text"],
            "source": meta[i]["source"],
            "page": meta[i]["page"],
            "score": round(score, 4),
        }
        for i, score in chosen
    ]