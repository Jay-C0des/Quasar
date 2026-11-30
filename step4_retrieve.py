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
MAX_CHUNKS = 9     # cap for ordinary topic-search prompts
UNIT_SAMPLE_INITIAL = 36  # broad coverage for whole-unit question generation
UNIT_SAMPLE_EXPANDED = 56 # one controlled expansion if the first generation lacks evidence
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
             per_topic=PER_TOPIC, max_chunks=MAX_CHUNKS, strict_source=False):
    """
    source: None, a single filename, or a list of filenames (for multi-unit requests).
    strict_source: when True, a source filter that matches nothing in the index is a hard
    error (raises ValueError) instead of being silently dropped. Used for explicit unit
    requests, where falling back to an unfiltered search would be wrong. The general-purpose
    "Limit to one PDF" dropdown in Settings keeps the old, looser default (strict_source=False)
    since app.py already validates that source against list_sources() before calling here.
    """
    vecs, meta = _load_index()

    if queries:
        search_queries = queries[:3]
        multi = len(search_queries) > 1
    else:
        topics = split_topics(question)
        # For vague prompts, expand with related terms
        expanded = _expand_query(question)
        search_queries = [question] + topics + [expanded]
        multi = bool(topics) or expanded != question

    sources = None
    if source:
        sources = [source] if isinstance(source, str) else list(source)

    mask = None
    if sources:
        mask = np.array([m["source"] in sources for m in meta])
        if not mask.any():
            if strict_source:
                raise ValueError(f"No indexed passages found for source(s): {sources}")
            mask = None  # legacy fallback, kept only for the non-strict dropdown path

    embeddings = embed_queries(search_queries)

    # Use a larger initial candidate set to increase chances of finding relevant material
    per_query = per_topic if multi else min(k * 3, 24)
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


def _expand_query(question):
    """Expand a vague question with related physics/quantum computing terms
    to improve retrieval coverage for prompts that may use generic wording."""
    vague_terms = {
        "quantum": "quantum mechanics wave function schr",
        "entanglement": "qubit bell inequality",
        "confinement": "nanoscale quantum dot",
        "qubit": "quantum two-level system",
        "superposition": "quantum state superposition",
        "spin": "magnetic moment polarization",
        "decoherence": "quantum coherence relaxation",
    }
    q = question.lower()
    for term, expansion in vague_terms.items():
        if term in q:
            # Append expansion only if not already present
            if expansion not in q:
                return question + " " + expansion
    return question

def _safe_page_number(value):
    """Convert page metadata to an integer for stable document ordering."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _allocate_source_budgets(source_entries, total_budget):
    """Distribute a chunk budget evenly across requested documents without
    assigning more chunks to a source than it actually contains."""
    sources = list(source_entries)
    budgets = {source: 0 for source in sources}
    capacities = {source: len(source_entries[source]) for source in sources}
    remaining = min(max(0, int(total_budget)), sum(capacities.values()))

    while remaining:
        progressed = False
        for source in sources:
            if budgets[source] < capacities[source] and remaining > 0:
                budgets[source] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    return budgets


def retrieve_unit_sample(sources, k=UNIT_SAMPLE_INITIAL):
    """Build a broad, page-diverse sample from the complete requested unit(s).

    Unlike semantic retrieval, whole-unit practice requests should not depend
    on a single query embedding. The first pass samples across the full page
    range, selecting at least one passage from as many distinct pages as the
    budget permits. If the budget exceeds the number of pages, it adds further
    chunks from pages that contain multiple chunks.

    A requested source that is absent from the index is a hard error. This
    function never falls back to another document.
    """
    _, meta = _load_index()
    if isinstance(sources, str):
        requested = [sources]
    else:
        requested = list(sources or [])

    # Preserve order while removing duplicates.
    requested = list(dict.fromkeys(requested))
    if not requested:
        raise ValueError("Whole-unit retrieval requires at least one source filename.")

    indexed_sources = {item.get("source") for item in meta}
    missing = [source for source in requested if source not in indexed_sources]
    if missing:
        raise ValueError(f"No indexed passages found for requested source(s): {missing}")

    source_entries = {
        source: [
            (index, item)
            for index, item in enumerate(meta)
            if item.get("source") == source and str(item.get("text", "")).strip()
        ]
        for source in requested
    }
    empty_sources = [source for source, entries in source_entries.items() if not entries]
    if empty_sources:
        raise ValueError(f"Requested source(s) contain no readable indexed passages: {empty_sources}")

    budget = max(len(requested), int(k))
    budgets = _allocate_source_budgets(source_entries, budget)
    selected = []

    for source in requested:
        entries = sorted(
            source_entries[source],
            key=lambda pair: (_safe_page_number(pair[1].get("page")), pair[0]),
        )
        source_budget = budgets[source]
        if source_budget <= 0:
            continue

        by_page = {}
        for index, item in entries:
            page = _safe_page_number(item.get("page"))
            by_page.setdefault(page, []).append((index, item))

        pages = sorted(by_page)
        chosen_for_source = []
        seen_indices = set()

        # Pass 1: choose one passage from pages distributed over the entire unit.
        page_count = min(source_budget, len(pages))
        page_positions = np.linspace(0, len(pages) - 1, num=page_count, dtype=int)
        for position in page_positions:
            page = pages[int(position)]
            page_entries = by_page[page]
            index, item = page_entries[0]
            if index not in seen_indices:
                seen_indices.add(index)
                chosen_for_source.append((index, item))

        # Pass 2: if the unit has fewer pages than the budget, include additional
        # chunks from multi-chunk pages, spaced over the remaining document content.
        remaining_entries = [pair for pair in entries if pair[0] not in seen_indices]
        needed = source_budget - len(chosen_for_source)
        if needed > 0 and remaining_entries:
            positions = np.linspace(
                0,
                len(remaining_entries) - 1,
                num=min(needed, len(remaining_entries)),
                dtype=int,
            )
            for position in positions:
                index, item = remaining_entries[int(position)]
                if index not in seen_indices:
                    seen_indices.add(index)
                    chosen_for_source.append((index, item))

        # Preserve page/document order in the final prompt for easier source review.
        chosen_for_source.sort(
            key=lambda pair: (_safe_page_number(pair[1].get("page")), pair[0])
        )
        for index, item in chosen_for_source:
            selected.append({
                "text": item.get("text", ""),
                "source": source,
                "page": item.get("page", "?"),
                "score": None,
                "unit_sample": True,
            })

    print(
        f"[unit-retrieval] requested={requested} budgets={budgets} "
        f"returned={len(selected)} pages={len({(h['source'], h['page']) for h in selected})}",
        flush=True,
    )
    return selected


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

    budget_per_document = max(1, min(per_document, max_chunks // len(sources)))
    selected = []

    for source_name in sources:
        entries = sorted(
            grouped[source_name],
            key=lambda pair: (int(pair[1].get("page", 0)), pair[0])
        )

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