"""Build the persistent visual index for the course PDFs.

This command is intentionally independent from ``ingest.py`` (the text
pipeline). Running ``python ingest.py`` only extracts text, OCRs, chunks and
embeds text; it never triggers the expensive Gemini visual-detection work. The
visual index is built only when this script is run explicitly.

Usage::

    python build_visual_index.py                 # incremental (recommended)
    python build_visual_index.py --dry-run       # show what would change
    python build_visual_index.py --source "Unit4_Quantum_Computing.pdf"
    python build_visual_index.py --rebuild       # full rebuild from scratch
    python build_visual_index.py --model gemini-2.5-flash --zoom 3.0

Incremental behaviour:

* Unchanged PDFs (matching SHA-256 fingerprint) are skipped.
* New PDFs are processed.
* Modified PDFs are reprocessed.
* Entries for deleted PDFs are removed.
* ``--source`` rebuilds just one PDF; ``--rebuild`` rebuilds everything.

The index is written with staging, validation and a timestamped backup, so an
interrupted run never destroys the previous working index.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import shutil
import tempfile
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

from extract_visuals import detect_visuals_with_ai, VisualElement
from step4_retrieve import EMBED_MODEL
from visual_index import (
    BASE_DIR,
    CROP_STAGING_DIR,
    DEFAULT_ZOOM,
    IMAGES_DIR,
    VISUAL_INDEX_DIR,
    build_diagram_metadata,
    commit_visual_index,
    compute_fingerprint,
    crop_and_validate,
    index_exists,
    load_visual_index,
    make_diagram_id,
)

load_dotenv()

DATA_DIR = os.path.join(BASE_DIR, "data")

# Coarse topic label per unit, used as background context for each diagram.
# Keys are canonical source filenames as they appear in data/.  Lookups use a
# case-insensitive, space-/special-char-tolerant match so that filenames with
# suffixes like "(1)" or extra spaces still resolve correctly.
_UNIT_TOPIC_MAP: Dict[str, List[str]] = {}
for k, v in {
    "Unit1_Semiconductor.pdf": ["semiconductor", "band theory", "carrier transport"],
    "Unit2_Laser_Fibre Optics.pdf": ["laser", "optical fibre", "stimulated emission"],
    "Unit3_Quantum_Mechanics.pdf": ["quantum mechanics", "wave function", "potential well"],
    "Unit4_Quantum_Computing.pdf": ["quantum computing", "qubit", "bloch sphere"],
    "Unit5_Superconductivity&Magnetism.pdf": ["superconductivity", "magnetism"],
    "Unit6_Nanotechnology.pdf": ["nanotechnology", "nanomaterial", "quantum dot"],
}.items():
    _UNIT_TOPIC_MAP[k.lower().replace(" ", "").replace("&", "").replace("_", "").lower()] = [
        t.lower() for t in v
    ]


def _normalize_source(name: str) -> str:
    """Normalise a source filename for matching: lower-case, strip file extension,
    strip spaces/amps/underscores, strip trailing parentheses and their contents,
    and strip trailing digits."""
    import re
    s = name.lower()
    s = os.path.splitext(s)[0]  # strip .pdf extension
    s = re.sub(r"\s+", "", s)          # remove all whitespace
    s = re.sub(r"&", "", s)             # remove ampersands
    s = re.sub(r"_", "", s)             # remove underscores
    s = re.sub(r"\(\d+\)\s*\.", "", s)  # strip "(1).", "(2)." etc at end
    s = re.sub(r"\(\d+\)\s*$", "", s)  # strip "(1)", "(2" at very end
    s = re.sub(r"\.\d+$", "", s)       # strip trailing ".1", ".2" etc
    s = re.sub(r"\d+$", "", s)          # strip trailing digits
    return s


_UNIT_TOPIC_MAP: Dict[str, List[str]] = {}
for k, v in {
    "Unit1_Semiconductor.pdf": ["semiconductor", "band theory", "carrier transport"],
    "Unit2_Laser_Fibre Optics.pdf": ["laser", "optical fibre", "stimulated emission"],
    "Unit3_Quantum_Mechanics.pdf": ["quantum mechanics", "wave function", "potential well"],
    "Unit4_Quantum_Computing.pdf": ["quantum computing", "qubit", "bloch sphere"],
    "Unit5_Superconductivity&Magnetism.pdf": ["superconductivity", "magnetism"],
    "Unit6_Nanotechnology.pdf": ["nanotechnology", "nanomaterial", "quantum dot"],
}.items():
    _UNIT_TOPIC_MAP[k.lower()] = [t.lower() for t in v]


def _resolve_unit_topics(source: str) -> List[str]:
    """Return the topic list for a given source filename.

    Match is tolerant of case, spaces, ampersands, underscores, trailing
    parentheses/suffixes such as "(1)", and trailing digits.
    """
    # Try exact lower-case match first.
    if source.lower() in _UNIT_TOPIC_MAP:
        return _UNIT_TOPIC_MAP[source.lower()]

    # Try normalised match.
    norm = _normalize_source(source)
    for canon, topics in _UNIT_TOPIC_MAP.items():
        if _normalize_source(canon) == norm:
            return topics

    # Last resort: substring match on the normalised forms.
    norm = _normalize_source(source)
    for canon, topics in _UNIT_TOPIC_MAP.items():
        if norm in _normalize_source(canon):
            return topics

    return []

# Embedding batch size and pacing (kept small and polite to the free tier).
EMBED_BATCH = 16


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------
def _embed_client():
    from google import genai

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("GEMINI_API_KEY is not set; cannot build the visual index.")
    return genai.Client(api_key=api_key)


def embed_diagram_texts(texts: List[str]) -> List[List[float]]:
    """Embed diagram description/keyword/topic text with the configured model."""
    if not texts:
        return []
    from google.genai import types

    client = _embed_client()
    vectors: List[List[float]] = []
    for start in range(0, len(texts), EMBED_BATCH):
        batch = texts[start:start + EMBED_BATCH]
        result = client.models.embed_content(
            model=EMBED_MODEL,
            contents=[
                types.Content(parts=[types.Part(text=f"title: none | text: {text}")])
                for text in batch
            ],
        )
        batch_vectors = [list(e.values) for e in result.embeddings]
        if len(batch_vectors) != len(batch):
            raise RuntimeError(
                f"expected {len(batch)} embeddings, got {len(batch_vectors)}"
            )
        vectors.extend(batch_vectors)
        if start + EMBED_BATCH < len(texts):
            time.sleep(1.0)
    return vectors


# ---------------------------------------------------------------------------
# Keyword / topic extraction (no extra API call)
# ---------------------------------------------------------------------------
_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "are", "was",
    "were", "which", "such", "shown", "shows", "show", "figure", "diagram",
    "graph", "page", "using", "used", "can", "has", "have", "not", "but", "all",
    "one", "two", "three", "also", "when", "where", "their", "there", "these",
    "those", "than", "then", "over", "under", "between", "within", "about",
}


def _keywords_from_text(text: str, limit: int = 8) -> List[str]:
    import re

    tokens = re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", str(text or ""))
    seen, keywords = set(), []
    for token in tokens:
        low = token.lower()
        if low in _STOPWORDS or low in seen:
            continue
        seen.add(low)
        keywords.append(low)
        if len(keywords) >= limit:
            break
    return keywords


def _page_text(doc: Any, page_number: int, max_chars: int = 600) -> str:
    try:
        text = doc[page_number - 1].get_text("text") or ""
    except Exception:
        return ""
    text = " ".join(text.split())
    return text[:max_chars]


# ---------------------------------------------------------------------------
# Per-PDF processing
# ---------------------------------------------------------------------------
def process_pdf(
    path: str,
    source: str,
    model: str,
    zoom: float,
    fingerprint: str,
    crop_images_dir: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[List[float]]]:
    """Detect, crop, describe and embed every diagram in one PDF.

    Returns ``(diagrams, embeddings)`` where ``embeddings`` is a list of row
    vectors aligned with ``diagrams``. Raises on unrecoverable failure so the
    caller can abort the whole build rather than commit a partial index.

    If ``crop_images_dir`` is provided, newly generated crops are written
    directly into that directory. The caller owns this directory and removes
    it only after ``commit_visual_index`` succeeds.
    """
    import pymupdf

    elements = detect_visuals_with_ai(path, model=model)
    if not elements:
        print(f"  [warn] {source}: Gemini returned no visuals", flush=True)
        return [], []

    diagrams: List[Dict[str, Any]] = []
    embeddings: List[List[float]] = []
    doc = pymupdf.open(path)
    accepted = 0
    rejected = 0
    try:
        for element in elements:
            if not (1 <= element.page_number <= len(doc)):
                print(
                    f"  [reject] page {element.page_number} out of range: "
                    f"{element.description!r}",
                    flush=True,
                )
                rejected += 1
                continue

            accepted += 1
            diagram_id = make_diagram_id(
                source, element.page_number, accepted, fingerprint
            )
            image_name = f"{diagram_id}.png"

            # The crop directory directly contains image files. Transaction
            # staging is managed separately by visual_index.commit_visual_index.
            if crop_images_dir:
                out_path = os.path.join(crop_images_dir, image_name)
            else:
                out_path = os.path.join(IMAGES_DIR, image_name)

            try:
                crop = crop_and_validate(
                    doc, element.page_number, element.box_2d, out_path, zoom=zoom
                )
            except ValueError as exc:
                print(f"  [reject] {element.description!r}: {exc}", flush=True)
                rejected += 1
                accepted -= 1
                continue

            page_text = _page_text(doc, element.page_number)
            description = str(element.description or "").strip()
            keywords = _keywords_from_text(f"{description} {page_text}")
            topics = list(_resolve_unit_topics(source))

            metadata = build_diagram_metadata(
                diagram_id=diagram_id,
                source=source,
                page=element.page_number,
                description=description,
                keywords=keywords,
                topics=topics,
                box_2d=crop["box_2d"],
                crop=crop,
                fingerprint=fingerprint,
                embed_model=EMBED_MODEL,
            )
            diagrams.append(metadata)

            embed_text = " ".join(
                [description, " ".join(keywords), " ".join(topics), page_text]
            ).strip()
            embeddings.append(embed_text)
            print(
                f"  [ok] p{element.page_number} {crop['width']}x{crop['height']} "
                f"<- {description[:70]!r}",
                flush=True,
            )
    finally:
        doc.close()

    print(
        f"  {source}: accepted {len(diagrams)}, rejected {rejected} "
        f"(of {len(elements)} detected)",
        flush=True,
    )

    vectors = embed_diagram_texts(embeddings) if embeddings else []
    return diagrams, vectors


# ---------------------------------------------------------------------------
# Index assembly
# ---------------------------------------------------------------------------
def _existing_by_source(index: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Group existing diagrams + embedding rows by source filename."""
    grouped: Dict[str, Dict[str, Any]] = {}
    diagrams = index.get("diagrams") or []
    embeddings = index.get("embeddings")
    for position, diagram in enumerate(diagrams):
        source = diagram.get("source")
        if not source:
            continue
        bucket = grouped.setdefault(source, {"diagrams": [], "rows": []})
        bucket["diagrams"].append(diagram)
        if embeddings is not None and position < len(embeddings):
            bucket["rows"].append(list(embeddings[position]))
    return grouped


def build_index(args: argparse.Namespace) -> int:
    all_pdf_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.pdf")))
    if not all_pdf_files:
        print(f"No PDFs found in {DATA_DIR}/", file=sys.stderr)
        return 1

    # Keep the complete source inventory separate from the processing subset.
    # This is essential for --source updates to preserve unrelated units.
    available_sources = {os.path.basename(p) for p in all_pdf_files}
    pdf_files = list(all_pdf_files)

    if args.source:
        wanted = args.source
        if wanted not in available_sources:
            print(
                f"--source {wanted!r} is not in {DATA_DIR}/. Available: "
                f"{sorted(available_sources)}",
                file=sys.stderr,
            )
            return 1
    else:
        wanted = None

    if args.rebuild and args.source:
        # --source --rebuild: force-rebuild only the selected PDF,
        # preserving every other source's diagrams and embeddings unchanged.
        pdf_files = [p for p in pdf_files if os.path.basename(p) == wanted]
    elif args.rebuild:
        # --rebuild alone: full rebuild from scratch (all PDFs).
        pass
    elif args.source:
        # --source alone: incrementally update only the selected PDF,
        # preserving every other source's diagrams and embeddings unchanged.
        pdf_files = [p for p in pdf_files if os.path.basename(p) == wanted]
    # If neither --source nor --rebuild: incremental over all available PDFs.

    existing_index = load_visual_index() if index_exists() else {
        "diagrams": [], "embeddings": None, "manifest": {},
    }
    existing_by_source = _existing_by_source(existing_index)
    existing_fingerprints = (existing_index.get("manifest") or {}).get("fingerprints", {})

    # Decide which PDFs need work.
    plan: List[Tuple[str, str, str]] = []  # (path, source, action)
    for path in pdf_files:
        source = os.path.basename(path)
        fingerprint = compute_fingerprint(path)
        prior = existing_by_source.get(source)
        prior_fp = existing_fingerprints.get(source)
        if args.rebuild:
            action = "rebuild"
        elif prior is None:
            action = "new"
        elif prior_fp != fingerprint:
            action = "modified"
        else:
            action = "unchanged"
        plan.append((path, source, action))

    deleted_sources = sorted(
        s for s in existing_by_source if s not in available_sources
    )

    print("\n=== Visual index plan ===")
    for _path, source, action in plan:
        print(f"  {action:9s} {source}")
    for source in deleted_sources:
        print(f"  {'delete':9s} {source} (no longer in data/)")
    print("========================\n", flush=True)

    if args.dry_run:
        print("Dry run: no files were written and no API calls were made.")
        return 0

    # --- Assembly with partial-source preservation ---
    # Start with a fresh index structure.  For each source in the plan we
    # either reuse existing diagrams/embeddings (unchanged) or replace them
    # with freshly produced ones.  Sources not mentioned in the plan retain
    # their existing entries from the loaded index.
    new_diagrams: List[Dict[str, Any]] = []
    new_rows: List[List[float]] = []
    new_fingerprints: Dict[str, str] = {}
    processed_sources: List[str] = []

    # Index all sources that exist in the current data directory, not merely
    # the filtered subset being processed by --source.
    pdf_sources = {os.path.basename(p): p for p in all_pdf_files}

    # Step 1: Seed the new index with existing entries for sources that are
    # present in data/ but NOT being actively rebuilt in this run.
    for source in pdf_sources:
        if source not in [s for _, s, _ in plan]:
            # This source is present in data/ and not being processed now.
            # Copy its existing diagrams/embeddings unchanged.
            bucket = existing_by_source.get(source)
            if bucket:
                new_diagrams.extend(bucket["diagrams"])
                new_rows.extend(bucket["rows"])
                new_fingerprints[source] = existing_fingerprints.get(source, "")
                processed_sources.append(source)

    # Each run gets an isolated crop directory. Commit staging is created and
    # cleaned independently by visual_index.py, so it can never erase crops.
    os.makedirs(CROP_STAGING_DIR, exist_ok=True)
    crop_run_dir = tempfile.mkdtemp(prefix="run_", dir=CROP_STAGING_DIR)
    crop_images_dir = os.path.join(crop_run_dir, "images")
    os.makedirs(crop_images_dir, exist_ok=True)

    # Step 2: Process each PDF in the plan, overwriting/replacing as needed.
    for path, source, action in plan:
        if action == "unchanged":
            bucket = existing_by_source[source]
            new_diagrams.extend(bucket["diagrams"])
            new_rows.extend(bucket["rows"])
            new_fingerprints[source] = existing_fingerprints.get(source, "")
            processed_sources.append(source)
            print(f"[skip] {source} (unchanged)", flush=True)
            continue

        print(f"\n[process] {source} ({action})", flush=True)
        fingerprint = compute_fingerprint(path)
        diagrams, vectors = process_pdf(
            path, source, args.model, args.zoom, fingerprint,
            crop_images_dir=crop_images_dir,
        )
        if not diagrams:
            print(
                f"  [warn] no diagrams produced for {source}; keeping any "
                f"previous entries for it",
                flush=True,
            )
            bucket = existing_by_source.get(source)
            if bucket:
                new_diagrams.extend(bucket["diagrams"])
                new_rows.extend(bucket["rows"])
                new_fingerprints[source] = existing_fingerprints.get(source, "")
                processed_sources.append(source)
            continue

        # Merge new diagrams/embeddings with the preserved base.
        new_diagrams.extend(diagrams)
        new_rows.extend(vectors)
        new_fingerprints[source] = fingerprint
        processed_sources.append(source)

    # Guard: embeddings must align with diagrams.
    embeddings_matrix = None
    if new_rows and len(new_rows) == len(new_diagrams):
        import numpy as np

        embeddings_matrix = np.asarray(new_rows, dtype=np.float32)
    elif new_rows and len(new_rows) != len(new_diagrams):
        print(
            f"[error] embedding/diagram count mismatch "
            f"({len(new_rows)} vs {len(new_diagrams)}); aborting to protect "
            f"the existing index",
            file=sys.stderr,
        )
        return 1

    manifest = {
        "embed_model": EMBED_MODEL,
        "diagrams": len(new_diagrams),
        "sources": sorted(processed_sources),
        "fingerprints": new_fingerprints,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    ok, message = commit_visual_index(
        new_diagrams,
        embeddings_matrix,
        manifest,
        crop_images_dir=crop_images_dir,
    )
    if not ok:
        print(f"[error] commit failed: {message}", file=sys.stderr)
        print(f"[debug] crop files retained at: {crop_images_dir}", file=sys.stderr)
        return 1

    # Crops are removed only after the persistent commit reports success.
    shutil.rmtree(crop_run_dir, ignore_errors=True)
    print(f"\nVisual index ready: {message}")
    for source in sorted(processed_sources):
        count = sum(1 for d in new_diagrams if d.get("source") == source)
        print(f"  {source}: {count} diagram(s)")
    return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the persistent visual index for the course PDFs."
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild the entire index from scratch (ignores fingerprints).",
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Rebuild only this PDF filename (must exist in data/).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show which PDFs would change without writing or calling the API.",
    )
    parser.add_argument(
        "--model",
        default="gemini-3.8-flash",
        help="Gemini model for visual detection (default: gemini-3.8-flash).",
    )
    parser.add_argument(
        "--zoom",
        type=float,
        default=DEFAULT_ZOOM,
        help=f"Render zoom for crops (default: {DEFAULT_ZOOM}).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    return build_index(args)


if __name__ == "__main__":
    raise SystemExit(main())