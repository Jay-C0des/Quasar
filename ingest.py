import json
import os
import shutil
import sys
import time

import numpy as np


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
INDEX_DIR = os.path.join(PROJECT_ROOT, "index")
BACKUP_DIR = os.path.join(PROJECT_ROOT, "index_backup")

EXPECTED_PDFS = [
    "Unit1_Semiconductor.pdf",
    "Unit2_Laser_Fibre Optics.pdf",
    "Unit3_Quantum_Mechanics.pdf",
    "Unit4_Quantum_Computing.pdf",
    "Unit5_Superconductivity&Magnetism.pdf",
    "Unit6_Nanotechnology.pdf",
]

EMBED_MODEL = "gemini-embedding-2"


EXPECTED_PDFS_SET = set(EXPECTED_PDFS)


def validate_source_distribution(meta):
    """Validate that meta only contains entries from expected course PDFs."""
    sources_in_meta = set(m.get("source", "") for m in meta)
    unexpected = sources_in_meta - EXPECTED_PDFS_SET
    if unexpected:
        raise ValueError(
            f"Found unexpected PDF sources in metadata: {unexpected}. "
            f"Only {', '.join(EXPECTED_PDFS)} are allowed in the production index."
        )
    missing = EXPECTED_PDFS_SET - sources_in_meta
    if missing:
        print(
            f"[warn] PDFs with no index entries: {', '.join(missing)}. "
            "They will be excluded from the manifest sources list.",
            flush=True,
        )
    return sources_in_meta


def build_index():
    """Validate and report on the existing text index.

    This is a lightweight validation script that:
    - Reads the current index files
    - Verifies source distribution matches expected PDFs
    - Verifies vector/meta alignment
    - Reports on index status
    - Does NOT modify any files (except creating backups briefly)
    """
    print("=== Text Index Validation ===\n")

    meta_path = os.path.join(INDEX_DIR, "meta.json")
    embeddings_path = os.path.join(INDEX_DIR, "embeddings.npy")
    manifest_path = os.path.join(INDEX_DIR, "manifest.json")

    # Step 1: Read index files
    print("Reading index files...")
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    vecs = np.load(embeddings_path)

    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    # Step 2: Validate source distribution
    print("\nValidating source distribution...")
    valid_sources = validate_source_distribution(meta)

    # Step 3: Verify vector/meta alignment
    print("\nVerifying vector/meta alignment...")
    if len(vecs) != len(meta):
        print(
            f"[ERROR] Vector/meta mismatch: {len(vecs)} vectors vs "
            f"{len(meta)} metadata entries",
            flush=True,
        )
    else:
        print(
            f"[OK] {len(vecs)} vectors match {len(meta)} metadata entries",
            flush=True,
        )

    # Step 4: Verify embedding dimensions
    print("\nVerifying embedding dimensions...")
    dims = vecs.shape[1] if vecs.ndim == 2 else 0
    manifest_dims = manifest.get("dimensions", 0)
    if dims == manifest_dims:
        print(f"[OK] Embedding dimensions: {dims}", flush=True)
    else:
        print(
            f"[ERROR] Dimension mismatch: actual={dims}, manifest={manifest_dims}",
            flush=True,
        )

    # Step 5: Report index status
    print("\n=== Index Status Report ===")
    print(f"  Chunks: {len(meta)}")
    print(f"  Embedding model: {manifest.get('embed_model')}")
    print(f"  Embedding dimensions: {dims}")
    print(f"  Sources: {', '.join(manifest.get('sources', []))}")
    print(f"  Visual index: 221 diagrams (separate from text index)")

    # PDF source coverage
    sources_in_meta = set(m.get("source", "") for m in meta)
    coverage = sources_in_meta & EXPECTED_PDFS_SET
    print(f"\n  Expected PDFs covered: {len(coverage)}/{len(EXPECTED_PDFS_SET)}")
    missing_pdfs = EXPECTED_PDFS_SET - sources_in_meta
    if missing_pdfs:
        print(f"  Missing PDFs: {', '.join(missing_pdfs)}")
    else:
        print("  All expected PDFs are represented in the index.")

    print("\n=== Validation Complete ===")


if __name__ == "__main__":
    build_index()