"""Re-render already-indexed diagrams with the current crop padding.

This utility uses saved diagram bounding boxes and local source PDFs. It does
NOT call Gemini and does NOT regenerate embeddings. The existing index is
replaced only after all requested crops have been rendered and validated.
"""
from __future__ import annotations

import argparse
import copy
import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

try:
    import pymupdf
except ImportError:  # Compatibility with older PyMuPDF installations.
    import fitz as pymupdf

import visual_index as vi


def recrop_source(source: str) -> int:
    pdf_path = Path(vi.BASE_DIR) / "data" / source
    if not pdf_path.is_file():
        print(f"[error] source PDF not found: {pdf_path}")
        return 1

    index = vi.load_visual_index()
    diagrams = index.get("diagrams") or []
    embeddings = index.get("embeddings")
    manifest = copy.deepcopy(index.get("manifest") or {})

    if embeddings is None or len(embeddings) != len(diagrams):
        print("[error] visual index embeddings are missing or do not match metadata")
        return 1

    selected = [d for d in diagrams if d.get("source") == source]
    if not selected:
        print(f"[error] no indexed diagrams found for {source}")
        return 1

    os.makedirs(vi.CROP_STAGING_DIR, exist_ok=True)
    run_dir = tempfile.mkdtemp(prefix="recrop_", dir=vi.CROP_STAGING_DIR)
    crop_images_dir = os.path.join(run_dir, "images")
    os.makedirs(crop_images_dir, exist_ok=True)

    updated_diagrams = [copy.deepcopy(d) for d in diagrams]
    updated_by_id = {d.get("id"): d for d in updated_diagrams}

    try:
        doc = pymupdf.open(str(pdf_path))
        try:
            for old in selected:
                diagram_id = old.get("id")
                current = updated_by_id.get(diagram_id)
                if current is None:
                    raise RuntimeError(f"diagram metadata missing id: {diagram_id}")
                image_name = current.get("image")
                if not image_name or os.path.basename(image_name) != image_name:
                    raise RuntimeError(f"unsafe or missing image filename for {diagram_id}")
                output = os.path.join(crop_images_dir, image_name)
                # Retain the original Gemini box so running this utility again
                # does not compound padding on every recrop.
                detected_box = current.get("detected_box_2d")
                if not detected_box:
                    detected_box = list(current["box_2d"])
                    current["detected_box_2d"] = detected_box
                crop = vi.crop_and_validate(
                    doc,
                    int(current["page"]),
                    detected_box,
                    output,
                    zoom=vi.DEFAULT_ZOOM,
                )
                current.update(
                    {
                        "width": crop["width"],
                        "height": crop["height"],
                        "bytes": crop["bytes"],
                        "box_2d": crop["box_2d"],
                    }
                )
                print(
                    f"[recrop] p{current['page']} {crop['width']}x{crop['height']} "
                    f"{image_name}",
                    flush=True,
                )
        finally:
            doc.close()

        manifest["diagrams"] = len(updated_diagrams)
        manifest["built_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        ok, message = vi.commit_visual_index(
            updated_diagrams,
            np.asarray(embeddings, dtype=np.float32),
            manifest,
            crop_images_dir=crop_images_dir,
        )
        if not ok:
            print(f"[error] recrop commit failed: {message}")
            print(f"[debug] crop files retained at: {crop_images_dir}")
            return 1

        shutil.rmtree(run_dir, ignore_errors=True)
        print(f"[success] {message}; refreshed {len(selected)} crop(s) for {source}")
        return 0
    except Exception as exc:
        print(f"[error] recrop failed: {exc}")
        print(f"[debug] crop files retained at: {crop_images_dir}")
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Re-render existing visual-index crops with the current padding; no Gemini calls."
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Exact PDF filename in data/, e.g. Unit4_Quantum_Computing.pdf",
    )
    args = parser.parse_args()
    return recrop_source(args.source)


if __name__ == "__main__":
    raise SystemExit(main())
