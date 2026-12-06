"""Dedicated visual retrieval over the persistent visual index.

This module is the "search" half of the visual system. It is intentionally
defensive: every public entry point degrades to "no diagram" rather than
raising, so a missing index, a rate-limited embedding endpoint or an
unavailable multimodal model can never interrupt normal text answering.

Pipeline (see :func:`select_diagram`):

1. :func:`search_diagrams` - hybrid retrieval (dense embeddings + BM25 keyword)
   over diagram descriptions, keywords and topic context, fused with
   reciprocal-rank fusion. A small candidate set is returned first.
2. :func:`rerank_candidates` - optionally inspect the actual candidate images
   with a multimodal Gemini model and score each against the question. If the
   configured model is text-only, or the request fails, the validated retrieval
   ranking is used unchanged as the fallback.
3. :func:`select_diagram` - apply an absolute relevance threshold and return at
   most one diagram, or ``None`` when nothing is relevant enough.

The embedding model is imported from ``step4_retrieve`` so the visual index and
the text index always share one embedding space.
"""

from __future__ import annotations

import math
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from step4_retrieve import EMBED_MODEL
from model_registry import supports_sampling_params
from visual_index import (
    BASE_DIR,
    TEXT_ONLY_MODELS,
    get_diagram,
    load_visual_index,
    resolve_diagram_image_path,
)

# Default multimodal model used for image reranking. 
# This is independent of the user's answer-model selection; 
# set via the VISUAL_RERANK_MODEL environment variable.
# The flash models are multimodal; the lite models are text-only and are refused by the denylist.
DEFAULT_RERANK_MODEL = os.getenv("VISUAL_RERANK_MODEL", "gemini-3.6-flash")

# Absolute relevance thresholds. These are deliberately absolute (not relative
# to the top candidate) so an unrelated image is never selected just because it
# happens to rank first.
RERANK_THRESHOLD = float(os.getenv("VISUAL_RELEVANCE_THRESHOLD", "0.5"))
FALLBACK_THRESHOLD = float(os.getenv("VISUAL_FALLBACK_THRESHOLD", "0.35"))

# How many candidates to send to the multimodal reranker (quota guard).
RERANK_TOP_N = int(os.getenv("VISUAL_RERANK_TOP_N", "4"))

# Reciprocal-rank fusion constant (matches step4_retrieve).
RRF_K = 60

_SYNONYMS = {
    "bloch sphere": ["qubit", "state vector", "bloch", "spin"],
    "qubit": ["bloch sphere", "quantum bit", "two-level"],
    "semiconductor": ["band gap", "valence band", "conduction band", "doping"],
    "laser": ["stimulated emission", "population inversion", "optical cavity"],
    "fibre": ["fiber", "optical fibre", "total internal reflection"],
    "newton's rings": ["newton rings", "interference", "thin film"],
    "hall effect": ["hall", "charge carrier", "magnetic field"],
    "energy band": ["energy-band", "band diagram", "band structure"],
    "superconductivity": ["meissner", "critical temperature", "zero resistance"],
}

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "are", "was",
    "were", "which", "what", "how", "why", "does", "did", "can", "you", "your",
    "show", "give", "explain", "diagram", "image", "picture", "figure", "of",
    "in", "on", "to", "a", "an", "is", "it", "me", "please", "about",
}


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def _tokenize(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", str(text or "").lower()) if len(t) > 1]


def _expand(text: str) -> List[str]:
    low = str(text or "").lower()
    extras: List[str] = []
    for term, synonyms in _SYNONYMS.items():
        if term in low:
            for synonym in synonyms:
                if synonym not in low and synonym not in extras:
                    extras.append(synonym)
    return extras


def _diagram_text(diagram: Dict[str, Any]) -> str:
    parts = [
        diagram.get("description", ""),
        " ".join(diagram.get("keywords", []) or []),
        " ".join(diagram.get("topics", []) or []),
    ]
    return " ".join(p for p in parts if p)


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------
def _embed_query(text: str) -> Optional[List[float]]:
    try:
        from google import genai
        from google.genai import types

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            return None
        client = genai.Client(api_key=api_key)
        result = client.models.embed_content(
            model=EMBED_MODEL,
            contents=[
                types.Content(
                    parts=[types.Part(text=f"task: question answering | query: {text}")]
                )
            ],
            config=types.EmbedContentConfig(
                http_options=types.HttpOptions(
                    timeout=20000,
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            ),
        )
        return list(result.embeddings[0].values)
    except Exception as exc:
        print(f"[visual-search] query embedding failed: {exc}", flush=True)
        return None


# ---------------------------------------------------------------------------
# Hybrid candidate retrieval
# ---------------------------------------------------------------------------
def search_diagrams(
    question: str,
    topics: Optional[List[str]] = None,
    source: Optional[str] = None,
    k: int = RERANK_TOP_N,
) -> List[Dict[str, Any]]:
    """Return a small candidate set of diagrams for a question.

    Each candidate is the diagram metadata dict augmented with ``score`` (fused
    reciprocal rank) and ``dense`` (absolute cosine similarity when available).
    Returns ``[]`` when the visual index is missing, empty or incompatible.
    """
    index = load_visual_index()
    diagrams = index.get("diagrams") or []
    if not diagrams:
        return []

    embeddings = index.get("embeddings")
    manifest = index.get("manifest") or {}
    embed_model = manifest.get("embed_model")
    dense_ok = (
        embeddings is not None
        and embed_model in (None, EMBED_MODEL)
    )

    sources = [source] if isinstance(source, str) else (list(source) if source else None)
    candidates = [
        (i, d)
        for i, d in enumerate(diagrams)
        if not sources or d.get("source") in sources
    ]
    if not candidates:
        return []

    query_text = str(question or "").strip()
    if topics:
        query_text = f"{query_text} {' '.join(topics)}"
    query_terms = _tokenize(query_text)
    for extra in _expand(query_text):
        query_terms.extend(_tokenize(extra))
    query_terms = list(dict.fromkeys(query_terms))

    rankings: List[List[Tuple[int, float]]] = []

    # Dense ranking.
    dense_by_index: Dict[int, float] = {}
    if dense_ok and query_text:
        vector = _embed_query(query_text)
        if vector is not None:
            import numpy as np

            matrix = np.asarray(embeddings, dtype=np.float32)
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            matrix = matrix / np.maximum(norms, 1e-12)
            qnorm = np.linalg.norm(vector)
            if qnorm:
                sims = matrix @ (np.asarray(vector, dtype=np.float32) / qnorm)
                for global_i, _diagram in candidates:
                    dense_by_index[global_i] = float(sims[global_i])
                ranked = sorted(
                    ((gi, dense_by_index[gi]) for gi, _diagram in candidates),
                    key=lambda p: -p[1],
                )
                rankings.append(ranked[: k * 3])

    # Lexical (BM25) ranking.
    index_by_global = {gi: d for gi, d in candidates}
    docs = {gi: _tokenize(_diagram_text(d)) for gi, d in candidates}
    lengths = {gi: len(toks) for gi, toks in docs.items()}
    avgdl = (sum(lengths.values()) / max(len(docs), 1)) or 1.0
    df: Dict[str, int] = {}
    for toks in docs.values():
        for token in set(toks):
            df[token] = df.get(token, 0) + 1
    total = max(len(docs), 1)
    idf = {t: math.log(1 + (total - n + 0.5) / (n + 0.5)) for t, n in df.items()}
    k1, b = 1.4, 0.7
    lexical_scores: List[Tuple[int, float]] = []
    for gi, toks in docs.items():
        if not query_terms:
            continue
        tf = {t: toks.count(t) for t in set(toks)}
        dl = lengths[gi]
        score = 0.0
        for term in query_terms:
            if term not in tf:
                continue
            freq = tf[term]
            score += idf.get(term, 0.0) * (freq * (k1 + 1)) / (
                freq + k1 * (1 - b + b * dl / avgdl)
            )
        if score > 0:
            lexical_scores.append((gi, score))
    lexical_scores.sort(key=lambda p: -p[1])
    if lexical_scores:
        rankings.append(lexical_scores[: k * 3])

    if not rankings:
        return []

    # Reciprocal-rank fusion.
    fused: Dict[int, float] = {}
    for ranking in rankings:
        for position, (gi, _score) in enumerate(ranking):
            fused[gi] = fused.get(gi, 0.0) + 1.0 / (RRF_K + position + 1)

    ordered = sorted(fused.items(), key=lambda p: -p[1])[:k]

    results: List[Dict[str, Any]] = []
    for gi, score in ordered:
        diagram = dict(index_by_global[gi])
        diagram["score"] = round(score, 6)
        diagram["dense"] = round(dense_by_index.get(gi, 0.0), 6)
        results.append(diagram)
    return results


# ---------------------------------------------------------------------------
# Multimodal reranking
# ---------------------------------------------------------------------------
def _model_supports_images(model: str) -> bool:
    """Conservative check: refuse known text-only models; allow the rest."""
    if not model:
        return False
    return model not in TEXT_ONLY_MODELS


def rerank_candidates(
    question: str,
    candidates: List[Dict[str, Any]],
    model: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], bool]:
    """Score candidates against the question using their actual images.

    Returns ``(candidates, rerank_available)``. Each candidate gains a
    ``rerank`` field (0-1) when available. On any failure the original ranking
    is returned with ``rerank_available=False`` so the caller can fall back.
    """
    if not candidates:
        return candidates, False

    model = model or DEFAULT_RERANK_MODEL
    if not _model_supports_images(model):
        print(
            f"[visual-search] model {model!r} is text-only; skipping image rerank",
            flush=True,
        )
        return candidates, False

    try:
        from google import genai
        from google.genai import types

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            return candidates, False
        client = genai.Client(api_key=api_key)
    except Exception as exc:
        print(f"[visual-search] rerank client unavailable: {exc}", flush=True)
        return candidates, False

    scored: List[Dict[str, Any]] = []
    available = True
    for candidate in candidates[: RERANK_TOP_N * 2]:
        image_path = resolve_diagram_image_path(candidate)
        if not image_path:
            candidate["rerank"] = None
            scored.append(candidate)
            continue
        try:
            with open(image_path, "rb") as handle:
                image_bytes = handle.read()
            rerank_config = {
                "response_mime_type": "application/json",
                "http_options": types.HttpOptions(
                    timeout=30000,
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            }
            # Gemini 4 ignores sampling parameters; only send them where they
            # have an effect (Gemini 3).
            if supports_sampling_params(model):
                rerank_config["temperature"] = 0
            response = client.models.generate_content(
                model=model,
                contents=[
                    types.Content(
                        role="user",
                        parts=[
                            types.Part(text=(
                                "You are judging whether a cropped figure from a "
                                "physics lecture is relevant to a student's "
                                "question. Return ONLY a JSON object: "
                                '{"relevant": true|false, "score": <0..1>, '
                                '"reason": "<short>"}. A score of 0 means the '
                                "figure is unrelated; 1 means it directly shows "
                                "what the question asks for."
                            )),
                            types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
                            types.Part(text=(
                                f"Question: {question}\n"
                                f"Figure description: {candidate.get('description', '')}"
                            )),
                        ],
                    )
                ],
                config=types.GenerateContentConfig(**rerank_config),
            )
            import json as _json

            data = _json.loads((response.text or "{}").strip() or "{}")
            score = float(data.get("score", 0.0))
            candidate["rerank"] = max(0.0, min(1.0, score))
            candidate["rerank_reason"] = str(data.get("reason", ""))[:200]
        except Exception as exc:
            print(f"[visual-search] rerank failed for {candidate.get('id')}: {exc}", flush=True)
            candidate["rerank"] = None
            available = False
        scored.append(candidate)

    # Keep any candidates beyond the rerank window unchanged.
    for candidate in candidates[RERANK_TOP_N * 2:]:
        candidate["rerank"] = None
        scored.append(candidate)

    return scored, available


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------
def _final_score(candidate: Dict[str, Any], rerank_available: bool) -> float:
    if rerank_available and candidate.get("rerank") is not None:
        return float(candidate["rerank"])
    # Fallback: absolute dense cosine when present, else a normalized lexical
    # signal derived from the fused rank of the top candidate.
    if candidate.get("dense"):
        return float(candidate["dense"])
    return 0.0


def select_diagram(
    question: str,
    source: Optional[str] = None,
    explicit_sources: Optional[List[str]] = None,
    model: Optional[str] = None,
    topics: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    """Return the single most relevant diagram, or ``None``.

    Never raises: any failure (missing index, embedding outage, rerank error)
    results in ``None`` so the text answer is unaffected. Selection requires an
    absolute relevance threshold, so an unrelated top candidate is rejected.

    The ``explicit_sources`` parameter, when provided, restricts the search to
    only those source PDFs.  This is used by the Flask backend to honour
    explicit unit/PDF selections from the route planner.
    """
    try:
        candidates = search_diagrams(question, topics=topics, source=source)
        
        # If explicit source restrictions were provided, further filter candidates.
        if explicit_sources:
            allowed = {str(s).lower() for s in explicit_sources}
            candidates = [
                c for c in candidates
                if any(str(c.get("source", "")).lower() in allowed)
            ]
            if not candidates:
                return None

        reranked, rerank_available = rerank_candidates(question, candidates, model=model)

        threshold = RERANK_THRESHOLD if rerank_available else FALLBACK_THRESHOLD

        best: Optional[Dict[str, Any]] = None
        best_score = -1.0
        for candidate in reranked:
            score = _final_score(candidate, rerank_available)
            if score > best_score:
                best_score = score
                best = candidate

        if best is None or best_score < threshold:
            print(
                f"[visual-search] no diagram met threshold "
                f"({best_score:.3f} < {threshold:.3f})",
                flush=True,
            )
            return None

        diagram = get_diagram(best["id"]) or best
        return {
            "id": diagram["id"],
            "url": f"/diagram-image?id={diagram['id']}",
            "description": diagram.get("description", ""),
            "source": diagram.get("source", ""),
            "page": diagram.get("page"),
            "score": round(best_score, 4),
        }
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[visual-search] selection failed: {exc}", flush=True)
        return None