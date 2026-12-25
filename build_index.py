"""Build a *candidate* text index using the improved sentence-aware chunker.

This writes exclusively to ``index_candidate/`` and never touches the
production ``index/``. Run explicitly to validate a rebuild before any
promotion decision.
"""
import json
import os
import shutil
import sys
import tempfile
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
EMBED_BATCH = 96  # controlled batch size so the corpus is never sent in one request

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

DOC_PREFIX = "title: none | text: "


def _doc_prefix(text):
    return f"{DOC_PREFIX}{text}"


def embed_batch(texts):
    """Embed a controlled batch of texts.

    Raises on API errors or non-finite vectors so an incomplete build never
    masquerades as success.
    """
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=[
            types.Content(parts=[types.Part(text=_doc_prefix(t))]) for t in texts
        ],
        config=types.EmbedContentConfig(
            http_options=types.HttpOptions(
                timeout=60000,
                retry_options=types.HttpRetryOptions(attempts=3),
            ),
        ),
    )
    vecs = []
    for e in result.embeddings:
        v = np.array(e.values, dtype=np.float32)
        if not np.all(np.isfinite(v)):
            raise ValueError("Embedding contains non-finite values")
        vecs.append(v)
    return vecs


def embed_all(texts):
    """Embed all texts in controlled batches."""
    all_vecs = []
    for start in range(0, len(texts), EMBED_BATCH):
        batch = texts[start:start + EMBED_BATCH]
        all_vecs.extend(embed_batch(batch))
    return all_vecs


def atomic_write_json(path, obj):
    """Write JSON to ``path`` via a temp file + atomic replace."""
    dirn = os.path.dirname(path)
    fd, tmp = tempfile.mkstemp(dir=dirn, prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_write_npy(path, arr):
    """Write an .npy file to ``path`` via a temp file + atomic replace."""
    dirn = os.path.dirname(path)
    fd, tmp = tempfile.mkstemp(dir=dirn, prefix=".tmp_", suffix=".npy")
    try:
        with os.fdopen(fd, "wb") as f:
            np.save(f, arr)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def publish_candidate(staging_dir, candidate_dir):
    """Atomically swap the fully-built staging dir into place as candidate.

    If anything fails mid-way, the previous candidate (if any) is restored so
    an interrupted build never leaves a misleading, partially valid candidate.
    The production ``index/`` directory is never touched.
    """
    parent = os.path.dirname(candidate_dir)
    old_dir = candidate_dir + ".old"
    if os.path.exists(old_dir):
        shutil.rmtree(old_dir)
    if os.path.exists(candidate_dir):
        os.replace(candidate_dir, old_dir)
    try:
        os.replace(staging_dir, candidate_dir)
    except Exception:
        if os.path.exists(old_dir):
            os.replace(old_dir, candidate_dir)
        raise
    if os.path.exists(old_dir):
        shutil.rmtree(old_dir)


def main():
    # Fail clearly if any expected PDF is missing.
    missing_pdfs = [
        p for p in EXPECTED_PDFS
        if not os.path.exists(os.path.join(DATA_DIR, p))
    ]
    if missing_pdfs:
        raise FileNotFoundError(
            "Missing expected course PDF(s): " + ", ".join(missing_pdfs)
        )

    # Build into a staging directory so a partial build cannot be mistaken
    # for a valid candidate index.
    staging_dir = tempfile.mkdtemp(
        dir=os.path.dirname(CANDIDATE_DIR), prefix=".candidate_staging_"
    )
    try:
        all_chunks = []
        for pdf in EXPECTED_PDFS:
            path = os.path.join(DATA_DIR, pdf)
            pages = step2_chunk.load_pdf(path)
            chunks = step2_chunk.chunk_pages(
                pages, source=pdf, chunk_size=CHUNK_SIZE, overlap=OVERLAP
            )
            all_chunks.extend(chunks)
            print(
                f"  {pdf}: {len(pages)} pages -> {len(chunks)} chunks",
                flush=True,
            )

        if not all_chunks:
            raise ValueError("No chunks produced; aborting.")

        print(
            f"\nTotal chunks: {len(all_chunks)}. Embedding with {EMBED_MODEL}...",
            flush=True,
        )
        texts = [c["text"] for c in all_chunks]
        vecs = embed_all(texts)
        mat = np.stack(vecs).astype(np.float32)

        # Validation: vector count matches metadata count.
        if len(mat) != len(all_chunks):
            raise ValueError(
                f"vector/meta mismatch: {len(mat)} vs {len(all_chunks)}"
            )

        # Validation: dimensions and finite values.
        dims = mat.shape[1]
        if dims <= 0:
            raise ValueError(f"Invalid embedding dimensions: {dims}")
        if not np.all(np.isfinite(mat)):
            raise ValueError("Embeddings contain non-finite values")

        meta = [
            {"text": c["text"], "source": c["source"], "page": c["page"]}
            for c in all_chunks
        ]

        # Validation: all six expected sources are represented.
        sources = set(m["source"] for m in meta)
        missing = EXPECTED_PDFS_SET - sources
        if missing:
            raise ValueError(
                "Expected sources not represented in index: "
                + ", ".join(sorted(missing))
            )
        unexpected = sources - EXPECTED_PDFS_SET
        if unexpected:
            raise ValueError(
                "Unexpected sources in index: " + ", ".join(sorted(unexpected))
            )

        manifest = {
            "embed_model": EMBED_MODEL,
            "chunks": len(meta),
            "dimensions": int(dims),
            "sources": sorted(sources),
            "chunk_size": CHUNK_SIZE,
            "overlap": OVERLAP,
            "built_at": time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
            ),
        }

        # Write all candidate files into the staging dir first.
        atomic_write_json(os.path.join(staging_dir, "meta.json"), meta)
        atomic_write_npy(os.path.join(staging_dir, "embeddings.npy"), mat)
        atomic_write_json(os.path.join(staging_dir, "manifest.json"), manifest)

        # Atomically publish the complete candidate directory.
        publish_candidate(staging_dir, CANDIDATE_DIR)
        staging_dir = None  # already moved

        print(f"\nCandidate index written to {CANDIDATE_DIR}", flush=True)
        print(f"  chunks: {len(meta)}", flush=True)
        print(f"  dimensions: {dims}", flush=True)
        print(f"  sources: {sorted(sources)}", flush=True)
        print("  [candidate only - production index/ untouched]", flush=True)
        return 0
    finally:
        # Clean up any leftover staging dir if publish did not consume it.
        if staging_dir is not None and os.path.exists(staging_dir):
            shutil.rmtree(staging_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
