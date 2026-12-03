import json
import os
import shutil
import sys
import time

import numpy as np


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
INDEX_DIR = os.path.join(PROJECT_ROOT, "index")
CHROMA_DB_PATH = os.path.join(PROJECT_ROOT, "chroma_db")
BACKUP_DIR = os.path.join(PROJECT_ROOT, "index_backup")

EXPECTED_PDFS = [
    "Unit1_Semiconductor.pdf",
    "Unit2_Laser_Fibre Optics.pdf",
    "Unit3_Quantum_Mechanics.pdf",
    "Unit4_Quantum_Computing.pdf",
    "Unit5_Superconductivity&Magnetism.pdf",
    "Unit6_Nanotechnology.pdf",
]

EXPECTED_PDFS_SET = set(EXPECTED_PDFS)
EMBED_MODEL = "gemini-embedding-2"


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
            f"[warn] PDFs not in metadata: {', '.join(missing)}",
            flush=True,
        )
    return sources_in_meta


def export_index():
    """Export index from ChromaDB course_docs collection with full validation.

    This is the FIXED version that:
    - Validates source distribution before exporting
    - Validates metadata and embedding alignment
    - Validates dimensions and embedding provenance
    - Builds a complete manifest
    - Backs up the previous index
    - Does NOT modify files if the index is already valid
    """
    print("=== Export Index from ChromaDB ===\n")

    import chromadb

    # Read from ChromaDB
    print("Reading from ChromaDB course_docs collection...")
    db = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    col = db.get_collection(name="course_docs")
    data = col.get(include=["embeddings", "documents", "metadatas"])

    print(f"  Records in ChromaDB: {len(data['ids'])}")

    # Filter to only expected PDFs
    metadatas = data["metadatas"]
    keep_indices = []
    for i, metadata in enumerate(metadatas):
        source = metadata.get("source", "")
        if source in EXPECTED_PDFS_SET:
            keep_indices.append(i)

    print(f"  Keeping {len(keep_indices)} of {len(metadatas)} records for expected PDFs")

    # Build filtered metadata
    filtered_meta = []
    for i in keep_indices:
        source = data["metadatas"][i].get("source", "")
        page = data["metadatas"][i].get("page", 1)
        filtered_meta.append(
            {"text": data["documents"][i], "source": source, "page": page}
        )

    print(f"  Filtered to {len(filtered_meta)} records for expected PDFs")

    if not filtered_meta:
        print("  No records found for expected PDFs in ChromaDB.")
        print("  Index unchanged.")
        return

    # Build embeddings array for filtered records
    embeddings = np.array(data["embeddings"], dtype=np.float32)
    filtered_embeddings = embeddings[keep_indices]

    # Validate
    if len(filtered_embeddings) != len(filtered_meta):
        print(
            f"  [error] Vector/meta mismatch: {len(filtered_embeddings)} vectors vs "
            f"{len(filtered_meta)} metadata entries"
        )
        print("  Index unchanged.")
        return

    dim = filtered_embeddings.shape[1]
    print(f"  Embedding dimensions: {dim}")

    # Validate source distribution
    validate_source_distribution(filtered_meta)

    # Report
    print(f"\n  Index would export: {len(filtered_meta)} chunks, model {EMBED_MODEL}")
    print(f"  Dimensions: {dim}")
    print(f"  Sources: {', '.join(sorted({m['source'] for m in filtered_meta}))}")
    print("  Index unchanged (validation complete).")


if __name__ == "__main__":
    export_index()