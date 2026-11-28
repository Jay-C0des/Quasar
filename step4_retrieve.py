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
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        _state["vecs"] = vecs / np.maximum(norms, 1e-12)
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


def retrieve_all_documents(per_document=5, max_chunks=40):
    """Return evenly distributed representative passages from every indexed PDF.

    This route intentionally does not call the embedding API: a collection-wide
    overview should not be reduced to the nearest matches for one search query.
    It samples pages across each source so every indexed PDF is represented.
    """
    _, meta = _load_index()
    if not meta:
        return []

    grouped = {}
    for index, item in enumerate(meta):
        source_name = item.get("source", "Unknown source")
        grouped.setdefault(source_name, []).append((index, item))

    sources = sorted(grouped)
    if not sources:
        return []

    # Keep all documents represented while limiting the total prompt size.
    budget_per_document = max(1, min(per_document, max_chunks // len(sources)))
    selected = []

    for source_name in sources:
        entries = sorted(
            grouped[source_name],
            key=lambda pair: (int(pair[1].get("page", 0)), pair[0])
        )

        # Prefer distinct pages. If a PDF has fewer pages than the sampling
        # budget, use multiple chunks from its available pages where possible.
        by_page = {}
        for index, item in entries:
            by_page.setdefault(int(item.get("page", 0)), []).append((index, item))

        pages = sorted(by_page)
        if not pages:
            continue

        page_count = min(budget_per_document, len(pages))
        page_positions = np.linspace(0, len(pages) - 1, num=page_count, dtype=int)
        chosen_for_source = []
        seen_indices = set()

        for position in page_positions:
            page = pages[int(position)]
            index, item = by_page[page][0]
            if index not in seen_indices:
                seen_indices.add(index)
                chosen_for_source.append((index, item))

        # If the PDF has only a few distinct pages, fill remaining slots with
        # evenly spaced additional chunks (for example, long pages split twice).
        if len(chosen_for_source) < budget_per_document:
            remaining = [pair for pair in entries if pair[0] not in seen_indices]
            needed = budget_per_document - len(chosen_for_source)
            if remaining:
                positions = np.linspace(0, len(remaining) - 1,
                                        num=min(needed, len(remaining)), dtype=int)
                for position in positions:
                    pair = remaining[int(position)]
                    if pair[0] not in seen_indices:
                        seen_indices.add(pair[0])
                        chosen_for_source.append(pair)

        for index, item in chosen_for_source:
            selected.append({
                "text": item.get("text", ""),
                "source": source_name,
                "page": item.get("page", "?"),
                "score": None,
                "overview_sample": True,
            })

    return selected
