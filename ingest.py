import glob
import json
import os
import re
import sys
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

from step2_chunk import chunk_pages, load_pdf
from step4_retrieve import EMBED_MODEL

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

EMBED_BATCH = 16
# The free tier counts embedding quota per item per minute (100/min for
# gemini-embedding-2). Pacer keeps the run under that so it finishes unattended.
ITEMS_PER_MINUTE = 85
DATA_DIR = "data"
INDEX_DIR = "index"


def embed_documents(texts):
    """Embed document chunks with the retrieval task instruction attached.

    gemini-embedding-2 aggregates a plain list of strings into a single vector,
    so each chunk must be wrapped in its own Content object to get one vector each.
    """
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=[
            types.Content(parts=[types.Part(text=f"title: none | text: {text}")])
            for text in texts
        ],
    )
    vectors = [list(e.values) for e in result.embeddings]
    if len(vectors) != len(texts):
        raise RuntimeError(f"expected {len(texts)} embeddings, got {len(vectors)}")
    return vectors


def _retry_delay(exc, fallback):
    match = re.search(r"retry in ([\d.]+)s", str(exc)) or re.search(r"'retryDelay': '(\d+)s'", str(exc))
    if match:
        return max(float(match.group(1)), 5.0) + 2.0
    return fallback


def embed_batch_with_retry(texts, attempts=6):
    wait = 10.0
    for attempt in range(attempts):
        try:
            return embed_documents(texts)
        except Exception as exc:
            if attempt == attempts - 1:
                raise
            wait = _retry_delay(exc, wait)
            print(
                f"  [embed] attempt {attempt + 1} failed ({type(exc).__name__}), waiting {wait:.0f}s",
                flush=True,
            )
            time.sleep(wait)
            wait = min(wait * 1.5, 90.0)


def build_index():
    import numpy as np

    pdf_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.pdf")))
    if not pdf_files:
        raise SystemExit(f"No PDFs found in {DATA_DIR}/")

    meta, vectors = [], []
    seen_keys = set()

    for path in pdf_files:
        source = os.path.basename(path)
        pages = load_pdf(path)
        chunks = chunk_pages(pages, source=source)

        unique = []
        for chunk in chunks:
            key = (chunk["source"], chunk["page"], chunk["text"])
            if key not in seen_keys:
                seen_keys.add(key)
                unique.append(chunk)

        print(
            f"\n{source}: {len(pages)} pages with text, "
            f"{len(unique)} chunks ({len(chunks) - len(unique)} duplicates skipped)",
            flush=True,
        )
        if not unique:
            print(f"  [warn] no readable text extracted from {source}", flush=True)
            continue

        for start in range(0, len(unique), EMBED_BATCH):
            batch = unique[start:start + EMBED_BATCH]
            vectors.extend(embed_batch_with_retry([c["text"] for c in batch]))
            meta.extend(batch)
            print(f"  embedded chunks {start}-{start + len(batch) - 1}", flush=True)
            time.sleep(max(len(batch) * 60.0 / ITEMS_PER_MINUTE, 1.0))

    if not meta:
        raise SystemExit("Nothing was indexed; all PDFs failed text extraction.")

    os.makedirs(INDEX_DIR, exist_ok=True)
    np.save(os.path.join(INDEX_DIR, "embeddings.npy"), np.array(vectors, dtype=np.float32))
    with open(os.path.join(INDEX_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    with open(os.path.join(INDEX_DIR, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({
            "embed_model": EMBED_MODEL,
            "chunks": len(meta),
            "dimensions": len(vectors[0]) if vectors else 0,
            "sources": sorted({m["source"] for m in meta}),
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }, f, indent=2)

    print(f"\nIndex written: {len(meta)} chunks, {len(vectors[0])} dims, model {EMBED_MODEL}")
    for source in sorted({m["source"] for m in meta}):
        print(f"  {source}: {sum(1 for m in meta if m['source'] == source)} chunks")


if __name__ == "__main__":
    build_index()
    sys.exit(0)
