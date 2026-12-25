"""Build a *candidate* text index using the improved sentence-aware chunker.

This writes to ``index_candidate/`` and never touches the production ``index/``.
It is run explicitly to validate a rebuild before any promotion decision.
"""
import json
import os
import sys
import time

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
CANDIDATE_DIR = os.path.join(PROJECT_ROOT, "index_candidate")

EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-2")
CHUNK_SIZE = 900
OVERLAP = 140

EXPECTED_PDFS = [
    "Unit1_Semiconductor.pdf",
    "Unit2_Laser_Fibre Optics.pdf",
    "Unit3_Quantum_Mechanics.pdf",
    "Unit4_Quantum_Computing.pdf",
    "Unit5_Superconductivity&Magnetism.pdf",
    "Unit6_Nanotechnology.pdf",
]
EXPECTED_PDFS_SET = set(EXPECTED_PDFS)

sys.path.insert(0, PROJECT_ROOT)
import step2_chunk  # noqa: E402

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def _doc_prefix(text):
    return f"title: none | text: {text}"


def embed_texts(texts, kind="document"):
    """Embed a list of texts in one batched call."""
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=[
            types.Content(parts=[types.Part(text=_doc_prefix(t))])
            for t in texts
        ],
        config=types.EmbedContentConfig(
            http_options=types.HttpOptions(
                timeout=60000,
                retry_options=types.HttpRetryOptions(attempts=3),
            ),
        ),
    )
    return [np.array(e.values, dtype=np.float32) for e in result.embeddings]


def main():
    os.makedirs(CANDIDATE_DIR, exist_ok=True)

    all_chunks = []
    for pdf in EXPECTED_PDFS:
        path = os.path.join(DATA_DIR, pdf)
        if not os.path.exists(path):
            print(f"[warn] missing PDF: {pdf}", flush=True)
            continue
        pages = step2_chunk.load_pdf(path)
        chunks = step2_chunk.chunk_pages(pages, source=pdf, chunk_size=CHUNK_SIZE, overlap=OVERLAP)
        all_chunks.extend(chunks)
        print(f"  {pdf}: {len(pages)} pages -> {len(chunks)} chunks", flush=True)

    if not all_chunks:
        print("No chunks produced; aborting.", flush=True)
        return 1

    print(f"\nTotal chunks: {len(all_chunks)}. Embedding with {EMBED_MODEL}...", flush=True)
    texts = [c["text"] for c in all_chunks]
    vecs = embed_texts(texts, kind="document")
    mat = np.stack(vecs).astype(np.float32)

    # L2-normalize like the retriever does.
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat = mat / np.maximum(norms, 1e-12)

    meta = [{"text": c["text"], "source": c["source"], "page": c["page"]} for c in all_chunks]

    # --- Validation before writing ---
    if len(mat) != len(meta):
        raise ValueError(f"vector/meta mismatch: {len(mat)} vs {len(meta)}")
    dims = mat.shape[1]
    sources = set(m["source"] for m in meta)
    unexpected = sources - EXPECTED_PDFS_SET
    if unexpected:
        raise ValueError(f"unexpected sources: {unexpected}")
    missing = EXPECTED_PDFS_SET - sources
    if missing:
        print(f"[warn] PDFs with no index entries: {', '.join(missing)}", flush=True)

    # Write candidate index.
    with open(os.path.join(CANDIDATE_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    np.save(os.path.join(CANDIDATE_DIR, "embeddings.npy"), mat)
    manifest = {
        "embed_model": EMBED_MODEL,
        "chunks": len(meta),
        "dimensions": int(dims),
        "sources": sorted(sources),
        "chunk_size": CHUNK_SIZE,
        "overlap": OVERLAP,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(os.path.join(CANDIDATE_DIR, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nCandidate index written to {CANDIDATE_DIR}", flush=True)
    print(f"  chunks: {len(meta)}", flush=True)
    print(f"  dimensions: {dims}", flush=True)
    print(f"  sources: {sorted(sources)}", flush=True)
    print("  [candidate only - production index/ untouched]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
