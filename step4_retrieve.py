import json
import math
import os
import re
import threading
import time
from collections import OrderedDict

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

import latency

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# gemini-embedding-001 has a 1000-request/day free-tier cap that silently breaks
# the whole app once exhausted. gemini-embedding-2 is the current model; the two
# embedding spaces are incompatible, so the index must be rebuilt with whichever
# model is configured here (see ingest.py).
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-2")
TOP_K = 6
PER_TOPIC = 3
MAX_CHUNKS = 9
UNIT_SAMPLE_INITIAL = 36
UNIT_SAMPLE_EXPANDED = 56
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RRF_K = 60


def _env_bounded_int(name, default, minimum, maximum):
    try:
        value = int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        value = default
    return max(minimum, min(value, maximum))


# Bounded process-local embedding cache.  Keys include the configured embedding
# model plus whitespace/case-normalised query text; entries hold only query
# vectors (never passages or user-uploaded content).  Size is configurable and
# capped so memory cannot grow without bound.
EMBED_CACHE_SIZE = _env_bounded_int("EMBED_CACHE_SIZE", 256, 0, 4096)


class EmbeddingCache:
    """Thread-safe bounded LRU cache for query embeddings."""

    def __init__(self, max_size=EMBED_CACHE_SIZE):
        self._lock = threading.RLock()
        self._entries = OrderedDict()
        self._max_size = max(0, int(max_size))
        self._model = None
        self.stats = {"hits": 0, "misses": 0, "evictions": 0, "api_calls": 0}

    def configure(self, model, max_size):
        """Apply current configuration; clear entries when it changes."""
        max_size = max(0, int(max_size))
        with self._lock:
            if model != self._model or max_size != self._max_size:
                self._entries.clear()
                self._model = model
                self._max_size = max_size

    def get(self, key):
        with self._lock:
            vector = self._entries.get(key)
            if vector is None:
                self.stats["misses"] += 1
                return None
            self._entries.move_to_end(key)
            self.stats["hits"] += 1
            return vector.copy()

    def put(self, key, vector):
        with self._lock:
            if self._max_size <= 0:
                return
            if key in self._entries:
                self._entries.move_to_end(key)
            self._entries[key] = np.array(vector, dtype=np.float32, copy=True)
            while len(self._entries) > self._max_size:
                self._entries.popitem(last=False)
                self.stats["evictions"] += 1

    def clear(self, reset_stats=False):
        with self._lock:
            self._entries.clear()
            if reset_stats:
                self.stats = {"hits": 0, "misses": 0, "evictions": 0, "api_calls": 0}

    def note_api_call(self):
        with self._lock:
            self.stats["api_calls"] += 1

    def size(self):
        with self._lock:
            return len(self._entries)

    def snapshot(self):
        with self._lock:
            return dict(self.stats)


_EMBED_CACHE = EmbeddingCache(EMBED_CACHE_SIZE)


def clear_embedding_cache(reset_stats=True):
    """Clear the query embedding cache (useful for tests/config changes)."""
    _EMBED_CACHE.clear(reset_stats=reset_stats)


def embedding_cache_stats():
    return _EMBED_CACHE.snapshot()


def _normalize_embedding_text(text):
    return re.sub(r"\s+", " ", str(text or "")).strip().casefold()


def _embedding_cache_key(text, model=None):
    return (model or EMBED_MODEL, _normalize_embedding_text(text))

# Document-level relevance gate.  A question about one unit must not pull in
# chunks from unrelated units that merely share a few generic words.  After
# fusion we keep only documents whose best dense similarity is close to the
# top document (and above an absolute floor).  Recall is preserved by falling
# back to the ungated ranking when the gate would remove everything.
DOC_RELEVANCE_MARGIN = float(os.getenv("RETRIEVAL_DOC_MARGIN", "0.08"))
DOC_MIN_ABS = float(os.getenv("RETRIEVAL_DOC_MIN", "0.15"))

# Subject profiles used for subject-aware filtering.  This classifies the query
# and each document into broad physics subjects so an off-topic document (e.g. a
# laser unit for a diode question) is penalised even when it shares vocabulary
# such as "p-n junction" or "diode".  It is a soft, content-derived prior, not a
# hardcoded unit -> document map, so it generalises to new uploads.
SUBJECT_TERMS = {
    "semiconductor": [
        "pn junction", "p-n junction", "junction", "zener", "diode", "doping",
        "depletion", "avalanche", "forward bias", "reverse bias", "band gap",
        "conduction band", "valence band", "carrier", "rectifier",
    ],
    "laser": [
        "laser", "stimulated emission", "population inversion", "optical cavity",
        "gain medium", "lasing", "threshold current", "coherence", "resonator",
    ],
    "fibre": [
        "fibre", "fiber", "optical fibre", "total internal reflection",
        "numerical aperture", "attenuation", "dispersion", "cladding", "core",
    ],
    "quantum": [
        "quantum", "wave function", "superposition", "particle in a box",
        "rigid box", "potential well", "quantised", "quantized", "energy level",
        "uncertainty", "heisenberg", "de broglie", "wavelength", "photon",
    ],
    "quantum_computing": [
        "qubit", "bloch sphere", "entanglement", "quantum computing",
        "quantum gate", "quantum circuit", "superposition",
    ],
    "superconductivity": [
        "superconduct", "meissner", "bcs", "critical temperature",
        "zero resistance", "cooper pair", "type ii",
    ],
    "magnetism": [
        "magnetic", "ferromagnetic", "diamagnetic", "paramagnetic",
        "hysteresis", "permeability", "magnetic field",
    ],
    "nanotechnology": [
        "nanoparticle", "nanomaterial", "nanoscale", "quantum dot",
        "surface area to volume", "nanotech",
    ],
}

def _term_present(term, low):
    if " " in term or "-" in term:
        return term in low
    return re.search(r"\b" + re.escape(term) + r"\b", low) is not None


def classify_subjects(text):
    """Return ``{subject: score}`` for the broad physics subjects in ``text``."""
    low = str(text or "").lower()
    scores = {}
    for subject, terms in SUBJECT_TERMS.items():
        score = 0
        for term in terms:
            if _term_present(term, low):
                score += 1
        if score:
            scores[subject] = score
    return scores


def _doc_subject_map(meta):
    """Best-effort subject profile per source document.

    Prefers the (descriptive) filename, which is the most reliable signal, and
    falls back to the document's chunk text when the filename is uninformative.
    Cached in ``_state`` alongside the index.
    """
    if "doc_subjects" in _state:
        return _state["doc_subjects"]
    grouped = {}
    for item in meta:
        grouped.setdefault(item.get("source", ""), []).append(item.get("text", ""))
    doc_subjects = {}
    for source, texts in grouped.items():
        # Filenames use underscores/hyphens as separators; normalise them so
        # word-boundary term matching works ("Unit2_Laser_Fibre" -> "laser").
        by_name = classify_subjects(re.sub(r"[_\-]+", " ", source))
        if by_name:
            doc_subjects[source] = set(by_name)
        else:
            combined = " ".join(texts[:50])
            doc_subjects[source] = set(classify_subjects(combined))
    _state["doc_subjects"] = doc_subjects
    return doc_subjects

_state = {}
_lexical = {}

SYNONYMS = {
    "entanglement": ["entangled", "bell inequality", "epr", "non-local", "qubit correlation"],
    "entangled": ["entanglement", "bell inequality", "epr"],
    "confinement": ["quantum dot", "nanoscale", "particle in a box", "potential well", "nano"],
    "qubit": ["quantum bit", "two-level system", "bloch sphere"],
    "superposition": ["linear combination", "state vector", "wave function"],
    "decoherence": ["coherence", "relaxation", "environmental noise"],
    "tunneling": ["tunnel effect", "barrier penetration", "tunnel diode", "stm"],
    "superconductivity": ["superconductor", "meissner", "bcs", "critical temperature", "zero resistance"],
    "semiconductor": ["band gap", "valence band", "conduction band", "doping", "p-n junction"],
    "laser": ["stimulated emission", "population inversion", "optical cavity", "coherence"],
    "fibre": ["fiber", "optical fibre", "total internal reflection", "numerical aperture"],
    "nanotechnology": ["nanoparticle", "nanomaterial", "nanoscale", "quantum dot", "surface area to volume"],
    "magnetism": ["magnetic", "ferromagnetic", "diamagnetic", "hysteresis"],
}


def _stem(token):
    """Very small suffix stripper so that entanglement/entangled, confine/
    confinement and superconducting/superconductivity collapse together."""
    token = token.lower()
    for suffix in ("ational", "ization", "isation", "iveness", "fulness", "ousness",
                   "ations", "ation", "ements", "ement", "ities", "ity", "ings",
                   "ing", "ences", "ence", "ances", "ance", "ments", "ment",
                   "ness", "ions", "ion", "ers", "er", "ies", "ied", "ive",
                   "ous", "ful", "ial", "al", "ic", "ed", "es", "s"):
        if len(token) - len(suffix) >= 4 and token.endswith(suffix):
            token = token[: -len(suffix)]
            break
    return token


def _tokenize(text):
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", str(text or "").lower())]


def _embed_task_prefix(text, kind):
    """gemini-embedding-2 takes the task instruction in the text itself."""
    if kind == "query":
        return f"task: question answering | query: {text}"
    return f"title: none | text: {text}"


def _load_index():
    if "meta" not in _state:
        vec_path = os.path.join(BASE_DIR, "index", "embeddings.npy")
        meta_path = os.path.join(BASE_DIR, "index", "meta.json")
        manifest_path = os.path.join(BASE_DIR, "index", "manifest.json")

        try:
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
        except FileNotFoundError:
            meta = None
            print(
                "[index] CRITICAL: meta.json not found at " + meta_path,
                flush=True,
            )
        except json.JSONDecodeError as exc:
            meta = None
            print(
                f"[index] CRITICAL: meta.json is malformed at {meta_path}: {exc}",
                flush=True,
            )
        except Exception as exc:
            meta = None
            print(
                f"[index] CRITICAL: failed to load meta.json at {meta_path}: {type(exc).__name__}: {exc}",
                flush=True,
            )

        if meta is None or not isinstance(meta, list) or len(meta) == 0:
            _state["meta"] = None
            _state["vecs"] = None
            _state["manifest"] = {}
            return _state["vecs"], _state["meta"]

        if os.path.exists(vec_path):
            try:
                vecs = np.load(vec_path).astype(np.float32)
                if len(vecs) != len(meta):
                    print(
                        f"[index] vector/meta mismatch ({len(vecs)} vs {len(meta)}), ignoring vectors",
                        flush=True,
                    )
                    vecs = None
            except Exception as exc:
                print(
                    f"[index] CRITICAL: failed to load embeddings.npy: {type(exc).__name__}: {exc}",
                    flush=True,
                )
                vecs = None
        else:
            vecs = None

        manifest = {}
        if os.path.exists(manifest_path):
            try:
                with open(manifest_path, encoding="utf-8") as f:
                    manifest = json.load(f)
            except Exception:
                manifest = {}

        if vecs is not None and manifest.get("embed_model") not in (None, EMBED_MODEL):
            print(
                f"[index] embeddings were built with {manifest.get('embed_model')} but "
                f"{EMBED_MODEL} is configured; using lexical search until the index is rebuilt "
                f"(run: python ingest.py)",
                flush=True,
            )
            vecs = None

        if vecs is not None:
            try:
                norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                vecs = vecs / np.maximum(norms, 1e-12)
            except Exception:
                vecs = None

        _state["meta"] = meta
        _state["vecs"] = vecs
        _state["manifest"] = manifest
    return _state["vecs"], _state["meta"]


def _lexical_index():
    """BM25-style keyword index over the same chunks, so retrieval still works
    when the embedding endpoint is rate-limited or offline."""
    if "tokens" not in _lexical:
        _, meta = _load_index()
        docs = [_tokenize(m.get("text", "")) for m in meta]
        lengths = [len(d) for d in docs]
        df = {}
        for tokens in docs:
            for token in set(tokens):
                df[token] = df.get(token, 0) + 1
        total = max(len(docs), 1)
        idf = {t: math.log(1 + (total - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        _lexical["tokens"] = docs
        _lexical["tf"] = [dict((t, d.count(t)) for t in set(d)) for d in docs]
        _lexical["idf"] = idf
        _lexical["avgdl"] = (sum(lengths) / total) if total else 1.0
        _lexical["lengths"] = lengths
    return _lexical


def _lexical_scores(query_terms, restrict=None):
    index = _lexical_index()
    avgdl = index["avgdl"]
    k1, b = 1.4, 0.7
    scores = np.zeros(len(index["tokens"]), dtype=np.float32)
    if not query_terms:
        return scores
    for i, tf in enumerate(index["tf"]):
        if restrict is not None and not restrict[i]:
            continue
        dl = index["lengths"][i]
        score = 0.0
        for term, weight in query_terms:
            if term not in tf:
                continue
            freq = tf[term]
            idf = index["idf"].get(term, 0.0)
            score += weight * idf * (freq * (k1 + 1)) / (freq + k1 * (1 - b + b * dl / avgdl))
        scores[i] = score
    return scores


def _query_terms(text):
    terms = {}
    for token in _tokenize(text):
        if len(token) > 1:
            terms[token] = 1.0
    for word, extras in SYNONYMS.items():
        if word in str(text).lower():
            for extra in extras:
                for token in _tokenize(extra):
                    terms.setdefault(token, 0.5)
    return list(terms.items())


def _phrase_bonus(text, phrase):
    return 1.0 if phrase and phrase.lower() in str(text).lower() else 0.0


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
    raw_texts = [str(text) if text is not None else "" for text in texts]
    model = EMBED_MODEL
    _EMBED_CACHE.configure(model, EMBED_CACHE_SIZE)
    cache_start = time.perf_counter()
    keys = [_embedding_cache_key(text, model) for text in raw_texts]
    resolved = {}
    missing_keys = []
    missing_texts = []
    seen_keys = set()
    local_hits = 0
    local_misses = 0
    duplicates = 0

    for text, key in zip(raw_texts, keys):
        if key in seen_keys:
            duplicates += 1
            continue
        seen_keys.add(key)
        cached = _EMBED_CACHE.get(key)
        if cached is not None:
            resolved[key] = cached
            local_hits += 1
        else:
            local_misses += 1
            missing_keys.append(key)
            # Send the caller's original text on a miss; normalisation is used
            # only for cache lookup so query meaning/embedding inputs are unchanged.
            missing_texts.append(text)

    latency.log_stage(
        "embedding_cache",
        latency.elapsed_ms(cache_start),
        success=True,
        model=model,
        hits=local_hits,
        misses=local_misses,
        duplicates=duplicates,
        size=_EMBED_CACHE.size(),
    )

    if missing_keys:
        api_start = time.perf_counter()
        _EMBED_CACHE.note_api_call()
        try:
            result = client.models.embed_content(
                model=model,
                contents=[
                    types.Content(parts=[types.Part(text=_embed_task_prefix(text, "query"))])
                    for text in missing_texts
                ],
                config=types.EmbedContentConfig(
                    http_options=types.HttpOptions(
                        timeout=20000,
                        retry_options=types.HttpRetryOptions(attempts=2),
                    ),
                ),
            )
            embeddings = [np.array(e.values, dtype=np.float32) for e in result.embeddings]
            if len(embeddings) != len(missing_keys):
                raise ValueError(
                    f"embedding count mismatch: expected {len(missing_keys)}, got {len(embeddings)}"
                )
        except Exception as exc:
            latency.log_stage(
                "embedding_api",
                latency.elapsed_ms(api_start),
                success=False,
                model=model,
                queries=len(missing_keys),
                error_type=type(exc).__name__,
            )
            raise
        latency.log_stage(
            "embedding_api",
            latency.elapsed_ms(api_start),
            success=True,
            model=model,
            queries=len(missing_keys),
            cached=False,
        )
        for key, vector in zip(missing_keys, embeddings):
            _EMBED_CACHE.put(key, vector)
            resolved[key] = vector

    return [resolved[key].copy() for key in keys]


def _expand_query(question):
    """Append related physics terms so generic wording still matches the notes."""
    expansions, seen = [], str(question).lower()
    for term, extras in SYNONYMS.items():
        if term in seen:
            for extra in extras:
                if extra not in seen and extra not in expansions:
                    expansions.append(extra)
    return " ".join(expansions)


def _fuse(rankings):
    """Reciprocal-rank fusion: keeps dense and lexical results comparable
    without having to calibrate two very different score scales."""
    fused = {}
    for ranking in rankings:
        for position, (index, _score) in enumerate(ranking):
            fused[index] = fused.get(index, 0.0) + 1.0 / (RRF_K + position + 1)
    return sorted(fused.items(), key=lambda item: -item[1])


def retrieve(question, k=TOP_K, queries=None, source=None,
             per_topic=PER_TOPIC, max_chunks=MAX_CHUNKS, strict_source=False):
    """Hybrid (dense + keyword) retrieval over the exported index.

    Dense search is attempted first; if the embedding endpoint fails for any
    reason the keyword index still answers, so a quota error never turns into
    "could not access the course search service".
    """
    vecs, meta = _load_index()
    if not meta:
        return []

    if queries:
        # Always keep the student's own wording. The router paraphrases queries,
        # and a paraphrase can drop the literal term the course notes use
        # ("quantum confinement" -> "size dependence of bandgap"), which used to
        # produce a confident "I could not find this in the course notes."
        raw_queries = [str(q).strip() for q in queries if str(q).strip()][:3]
        search_queries = [question] + [q for q in raw_queries if q.lower() != question.lower()]
    else:
        topics = split_topics(question)
        search_queries = [question] + topics

    expanded = _expand_query(question)
    if expanded:
        search_queries.append(f"{question} {expanded}")
    search_queries = list(dict.fromkeys(search_queries))[:4]

    sources = None
    if source:
        sources = [source] if isinstance(source, str) else list(source)

    restrict = None
    if sources:
        restrict = np.array([m["source"] in sources for m in meta])
        if not restrict.any():
            if strict_source:
                raise ValueError(f"No indexed passages found for source(s): {sources}")
            restrict = None

    per_query = per_topic if len(search_queries) > 1 else min(k * 3, 24)

    rankings = []
    # Best dense similarity seen per document, used for the document-level gate.
    source_best_dense = {}

    if vecs is not None:
        dense_failed = False
        try:
            embeddings = embed_queries(search_queries)
        except Exception as exc:
            print(f"[retrieval] dense search unavailable ({type(exc).__name__}), using keyword search", flush=True)
            embeddings = []
            dense_failed = True
        dense_start = time.perf_counter()
        for query, vector in zip(search_queries, embeddings):
            norm = np.linalg.norm(vector)
            if not norm:
                continue
            sims = vecs @ (vector / norm)
            if restrict is not None:
                sims = np.where(restrict, sims, -1.0)
            top = np.argsort(-sims)[:per_query]
            for i in top:
                sim = float(sims[i])
                if sim <= -0.5:
                    continue
                src = meta[int(i)].get("source", "")
                if sim > source_best_dense.get(src, -1.0):
                    source_best_dense[src] = sim
            rankings.append([(int(i), float(sims[i])) for i in top if sims[i] > -0.5])
        latency.log_stage(
            "dense_vector_search",
            latency.elapsed_ms(dense_start),
            success=not dense_failed,
            model=EMBED_MODEL,
            vectors=len(embeddings),
            queries=len(search_queries),
        )

    lexical_start = time.perf_counter()
    lexical_rankings = 0
    for query in search_queries:
        scores = _lexical_scores(_query_terms(query), restrict)
        if not scores.any():
            continue
        top = np.argsort(-scores)[:per_query]
        rankings.append([(int(i), float(scores[i])) for i in top if scores[i] > 0])
        lexical_rankings += 1
    latency.log_stage(
        "lexical_retrieval",
        latency.elapsed_ms(lexical_start),
        success=True,
        queries=len(search_queries),
        rankings=lexical_rankings,
    )

    fusion_start = time.perf_counter()
    if not rankings:
        # Last resort: never return nothing when the index is non-empty.
        candidates = [i for i in range(len(meta)) if restrict is None or restrict[i]]
        rankings.append([(i, 0.0) for i in candidates[:max_chunks]])

    fused = _fuse(rankings)

    # Document-level relevance gate: drop documents whose best dense match is
    # clearly weaker than the top document, so a single-unit question does not
    # drag in unrelated units.  Falls back to the ungated list if it would
    # remove everything (never sacrifice recall to precision).
    gated = fused
    if source_best_dense:
        top_score = max(source_best_dense.values())
        cutoff = max(DOC_MIN_ABS, top_score - DOC_RELEVANCE_MARGIN)
        kept_sources = {s for s, sc in source_best_dense.items() if sc >= cutoff}
        filtered = [
            (i, sc) for (i, sc) in fused
            if meta[i].get("source", "") in kept_sources
        ]
        if filtered:
            gated = filtered
        print(
            f"[retrieval] doc-gate top={top_score:.3f} cutoff={cutoff:.3f} "
            f"kept={sorted(kept_sources)} dropped={sorted(set(source_best_dense) - kept_sources)}",
            flush=True,
        )

    # Subject-aware chunk filter (second relevance check before context build).
    # A chunk survives only if its document is on the query's subject, or it
    # contains a strong, distinctive query term.  This removes off-topic
    # documents that merely share generic or cross-subject vocabulary.
    query_subjects = set()
    for q in search_queries:
        scores = classify_subjects(q)
        if scores:
            query_subjects.add(max(scores, key=scores.get))
    if query_subjects and meta:
        doc_subjects = _doc_subject_map(meta)
        q_terms = {t for t, _w in _query_terms(" ".join(search_queries))}

        def _keep(item):
            text = item.get("text", "")
            doc_subs = doc_subjects.get(item.get("source", ""), set())
            # Off-topic document (subject disjoint from the query) is excluded
            # outright; a shared word like "diode" in a laser unit is not enough.
            if not (query_subjects & doc_subs):
                return False
            # On-topic document: require a subject or content match.
            if query_subjects & set(classify_subjects(text)):
                return True
            return bool(q_terms & set(_tokenize(text)))

        before = len(gated)
        filtered = [(i, sc) for (i, sc) in gated if _keep(meta[i])]
        if filtered:
            gated = filtered
        print(
            f"[retrieval] subject-filter query_subjects={sorted(query_subjects)} "
            f"before={before} after={len(gated)}",
            flush=True,
        )

    limit = max_chunks if len(search_queries) > 1 else k

    results = []
    for index, score in gated[:limit]:
        item = meta[index]
        results.append({
            "text": item.get("text", ""),
            "source": item.get("source", ""),
            "page": item.get("page", "?"),
            "score": round(score, 4),
        })
    latency.log_stage(
        "hybrid_fusion_filtering",
        latency.elapsed_ms(fusion_start),
        success=True,
        model=EMBED_MODEL,
        candidates=len(fused),
        results=len(results),
        source_filtered=bool(sources),
    )
    print(
        f"[retrieval] results={len(results)} "
        f"sources={sorted({r['source'] for r in results})} "
        f"pages={sorted({(r['source'], r['page']) for r in results})[:8]}",
        flush=True,
    )
    return results


def _safe_page_number(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _allocate_source_budgets(source_entries, total_budget):
    budgets = {s: 0 for s in source_entries}
    capacities = {s: len(e) for s, e in source_entries.items()}
    remaining = min(max(0, int(total_budget)), sum(capacities.values()))
    while remaining:
        progressed = False
        for source in source_entries:
            if budgets[source] < capacities[source] and remaining > 0:
                budgets[source] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    return budgets


def retrieve_unit_sample(sources, k=UNIT_SAMPLE_INITIAL):
    """Broad, page-diverse sample of whole unit(s) for practice-question runs."""
    _, meta = _load_index()
    requested = [sources] if isinstance(sources, str) else list(sources or [])
    requested = list(dict.fromkeys(requested))
    if not requested:
        raise ValueError("Whole-unit retrieval requires at least one source filename.")

    indexed = {item.get("source") for item in meta}
    missing = [s for s in requested if s not in indexed]
    if missing:
        raise ValueError(f"No indexed passages found for requested source(s): {missing}")

    source_entries = {
        source: [
            (i, item) for i, item in enumerate(meta)
            if item.get("source") == source and str(item.get("text", "")).strip()
        ]
        for source in requested
    }
    empty = [s for s, e in source_entries.items() if not e]
    if empty:
        raise ValueError(f"Requested source(s) contain no readable indexed passages: {empty}")

    budgets = _allocate_source_budgets(source_entries, max(len(requested), int(k)))
    selected = []

    for source in requested:
        entries = sorted(source_entries[source], key=lambda p: (_safe_page_number(p[1].get("page")), p[0]))
        budget = budgets[source]
        if budget <= 0:
            continue
        by_page = {}
        for index, item in entries:
            by_page.setdefault(_safe_page_number(item.get("page")), []).append((index, item))
        pages = sorted(by_page)
        chosen, seen = [], set()

        for position in np.linspace(0, len(pages) - 1, num=min(budget, len(pages)), dtype=int):
            index, item = by_page[pages[int(position)]][0]
            if index not in seen:
                seen.add(index)
                chosen.append((index, item))

        remaining = [p for p in entries if p[0] not in seen]
        needed = budget - len(chosen)
        if needed > 0 and remaining:
            for position in np.linspace(0, len(remaining) - 1, num=min(needed, len(remaining)), dtype=int):
                index, item = remaining[int(position)]
                if index not in seen:
                    seen.add(index)
                    chosen.append((index, item))

        chosen.sort(key=lambda p: (_safe_page_number(p[1].get("page")), p[0]))
        for _index, item in chosen:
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
    """Evenly distributed passages from every indexed PDF (no embedding call)."""
    _, meta = _load_index()
    grouped = {}
    for index, item in enumerate(meta):
        grouped.setdefault(item.get("source", "Unknown source"), []).append((index, item))

    sources = sorted(grouped)
    if not sources:
        return []

    budget_per_document = max(1, min(per_document, max_chunks // len(sources)))
    selected = []

    for source_name in sources:
        entries = sorted(grouped[source_name], key=lambda p: (_safe_page_number(p[1].get("page")), p[0]))
        by_page = {}
        for index, item in entries:
            by_page.setdefault(_safe_page_number(item.get("page")), []).append((index, item))
        pages = sorted(by_page)
        if not pages:
            continue

        chosen, seen = [], set()
        for position in np.linspace(0, len(pages) - 1, num=min(budget_per_document, len(pages)), dtype=int):
            index, item = by_page[pages[int(position)]][0]
            if index not in seen:
                seen.add(index)
                chosen.append((index, item))

        if len(chosen) < budget_per_document:
            remaining = [p for p in entries if p[0] not in seen]
            needed = budget_per_document - len(chosen)
            if remaining:
                for position in np.linspace(0, len(remaining) - 1, num=min(needed, len(remaining)), dtype=int):
                    pair = remaining[int(position)]
                    if pair[0] not in seen:
                        seen.add(pair[0])
                        chosen.append(pair)

        for _index, item in chosen:
            selected.append({
                "text": item.get("text", ""),
                "source": source_name,
                "page": item.get("page", "?"),
                "score": None,
                "overview_sample": True,
            })

    return selected
