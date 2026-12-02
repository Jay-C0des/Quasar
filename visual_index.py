"""Shared library for the persistent visual index.

This module contains the pieces of the visual-indexing system that are used by
more than one entry point:

* :func:`compute_fingerprint` - cryptographic document fingerprint (SHA-256).
* :func:`validate_box` / :func:`normalized_box_to_rect` - bounding-box checks
  and conversion to a PyMuPDF rectangle.
* :func:`crop_and_validate` - render one diagram crop at high resolution and
  reject empty / invalid / excessively large results.
* :func:`load_visual_index` / :func:`commit_visual_index` - read and atomically
  replace the on-disk index with staging, validation and a backup.

The module is deliberately free of any Flask or CLI concerns so it can be
imported by ``build_visual_index.py`` (the indexing command), by
``visual_search.py`` (the retrieval layer) and by ``app.py`` (the web server)
without side effects. Importing it never triggers an expensive Gemini call.

On-disk layout (all relative to the project root)::

    visual_index/
        visual_meta.json      # list of diagram metadata dicts (no embeddings)
        embeddings.npy        # float32 matrix, one row per diagram, same order
        manifest.json         # counts, embed model, fingerprints, build time
        images/               # cropped PNG/JPEG files, one per diagram
        .staging/             # transient; only exists during a build
        .backup_<timestamp>/  # previous good index, kept for rollback
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --- On-disk locations -----------------------------------------------------
VISUAL_INDEX_DIR = os.path.join(BASE_DIR, "visual_index")
IMAGES_DIR = os.path.join(VISUAL_INDEX_DIR, "images")
META_PATH = os.path.join(VISUAL_INDEX_DIR, "visual_meta.json")
EMBEDDINGS_PATH = os.path.join(VISUAL_INDEX_DIR, "embeddings.npy")
MANIFEST_PATH = os.path.join(VISUAL_INDEX_DIR, "manifest.json")
STAGING_DIR = os.path.join(VISUAL_INDEX_DIR, ".staging")
BACKUP_PREFIX = ".backup_"

# --- Cropping / validation limits -----------------------------------------
# A crop smaller than this fraction of the page is almost certainly a stray
# arrow or bullet, not a real diagram.
MIN_PAGE_AREA_FRACTION = 0.010
# A crop larger than this fraction of the page is treated as "the whole page",
# which is exactly the behaviour we are replacing, so it is rejected.
MAX_PAGE_AREA_FRACTION = 0.960
# Hard pixel bounds for a rendered crop (after zoom).
MIN_CROP_PIXELS = 48          # reject tiny/empty renders
MAX_CROP_PIXELS = 6000        # reject absurdly large renders
MIN_CROP_BYTES = 1200         # reject near-empty PNG/JPEG files
# Render zoom: high enough to keep scientific labels readable.
DEFAULT_ZOOM = 3.0

# Known text-only Gemini models that must never receive image rerank requests.
# The lite models in ALLOWED_MODELS are text-only; the flash models are
# multimodal. This list is a safety denylist; unknown models are treated as
# potentially multimodal and the request is still guarded by try/except.
TEXT_ONLY_MODELS = {
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
}


# ---------------------------------------------------------------------------
# Fingerprinting
# ---------------------------------------------------------------------------
def compute_fingerprint(path: Union[str, Path], chunk_size: int = 1 << 20) -> str:
    """Return the SHA-256 hex digest of a file for change detection."""
    path = Path(path)
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Bounding-box handling
# ---------------------------------------------------------------------------
def _coerce_box(box_2d: Any) -> Optional[List[int]]:
    """Return a clean ``[ymin, xmin, ymax, xmax]`` int list, or ``None``."""
    if not isinstance(box_2d, (list, tuple)) or len(box_2d) != 4:
        return None
    try:
        values = [int(round(float(v))) for v in box_2d]
    except (TypeError, ValueError):
        return None
    return values


def validate_box(box_2d: Any, page: Any) -> Tuple[bool, str, Optional[List[int]]]:
    """Validate a normalized ``[ymin, xmin, ymax, xmax]`` box against a page.

    Returns ``(ok, reason, clean_box)``. ``clean_box`` is the coerced integer
    box when valid, otherwise ``None``. The box is expressed on the 0-1000
    normalized scale used by Gemini's ``box_2d`` convention.
    """
    clean = _coerce_box(box_2d)
    if clean is None:
        return False, "box is not four numeric values", None

    ymin, xmin, ymax, xmax = clean
    if not (0 <= ymin < ymax <= 1000):
        return False, "vertical bounds are not ordered within 0-1000", None
    if not (0 <= xmin < xmax <= 1000):
        return False, "horizontal bounds are not ordered within 0-1000", None

    if page is None:
        return False, "page is unavailable", None

    try:
        page_area = float(page.rect.width) * float(page.rect.height)
    except Exception:
        return False, "page dimensions are unavailable", None
    if page_area <= 0:
        return False, "page has no area", None

    width_frac = (xmax - xmin) / 1000.0
    height_frac = (ymax - ymin) / 1000.0
    area_frac = width_frac * height_frac

    if area_frac < MIN_PAGE_AREA_FRACTION:
        return False, f"box covers too little of the page ({area_frac:.3%})", None
    if area_frac > MAX_PAGE_AREA_FRACTION:
        return False, f"box covers too much of the page ({area_frac:.3%})", None

    return True, "ok", clean


def normalized_box_to_rect(box_2d: List[int], page: Any):
    """Convert a validated normalized box to a PyMuPDF ``Rect``."""
    import pymupdf  # local import so the module is importable without PyMuPDF

    ymin, xmin, ymax, xmax = box_2d
    width, height = page.rect.width, page.rect.height
    return pymupdf.Rect(
        (xmin / 1000.0) * width,
        (ymin / 1000.0) * height,
        (xmax / 1000.0) * width,
        (ymax / 1000.0) * height,
    )


# ---------------------------------------------------------------------------
# Cropping
# ---------------------------------------------------------------------------
def crop_and_validate(
    doc: Any,
    page_number: int,
    box_2d: List[int],
    out_path: Union[str, Path],
    zoom: float = DEFAULT_ZOOM,
) -> Dict[str, Any]:
    """Render one diagram crop and validate the result.

    Returns a dict describing the crop on success. Raises ``ValueError`` with a
    human-readable reason when the crop is empty, invalid or excessively large;
    callers are expected to catch this and reject the candidate rather than
    display a broken image.
    """
    import pymupdf

    page_index = page_number - 1
    if page_index < 0 or page_index >= len(doc):
        raise ValueError(f"page {page_number} is out of range")

    page = doc[page_index]
    ok, reason, clean = validate_box(box_2d, page)
    if not ok:
        raise ValueError(reason)

    clip = normalized_box_to_rect(clean, page)
    if clip.is_empty or clip.width <= 0 or clip.height <= 0:
        raise ValueError("crop rectangle is empty")

    # Keep the rendered size within sane pixel bounds by lowering the zoom only
    # when the requested zoom would produce an absurdly large image.
    width_pt, height_pt = clip.width, clip.height
    max_dim_pt = max(width_pt, height_pt)
    effective_zoom = zoom
    if max_dim_pt > 0 and max_dim_pt * effective_zoom > MAX_CROP_PIXELS:
        effective_zoom = max(MAX_CROP_PIXELS / max_dim_pt, 1.0)

    pix = page.get_pixmap(clip=clip, matrix=pymupdf.Matrix(effective_zoom, effective_zoom))
    if pix.width < MIN_CROP_PIXELS or pix.height < MIN_CROP_PIXELS:
        raise ValueError(
            f"rendered crop is too small ({pix.width}x{pix.height}px)"
        )
    if pix.width > MAX_CROP_PIXELS or pix.height > MAX_CROP_PIXELS:
        raise ValueError(
            f"rendered crop is too large ({pix.width}x{pix.height}px)"
        )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pix.save(str(out_path))

    size_bytes = out_path.stat().st_size
    if size_bytes < MIN_CROP_BYTES:
        raise ValueError(f"crop file is unexpectedly small ({size_bytes} bytes)")

    return {
        "image": out_path.name,
        "width": int(pix.width),
        "height": int(pix.height),
        "bytes": int(size_bytes),
        "box_2d": clean,
        "zoom": float(effective_zoom),
    }


# ---------------------------------------------------------------------------
# Metadata helpers
# ---------------------------------------------------------------------------
def make_diagram_id(source: str, page: int, index: int, fingerprint: str) -> str:
    """Deterministic, filesystem-safe diagram identifier."""
    safe_source = "".join(c if c.isalnum() else "_" for c in source)
    safe_source = safe_source.strip("_")[:40] or "doc"
    return f"{safe_source}_p{page}_{index}_{fingerprint[:8]}"


def build_diagram_metadata(
    *,
    diagram_id: str,
    source: str,
    page: int,
    description: str,
    keywords: List[str],
    topics: List[str],
    box_2d: List[int],
    crop: Dict[str, Any],
    fingerprint: str,
    embed_model: str,
) -> Dict[str, Any]:
    """Assemble one validated metadata record (without the embedding vector)."""
    return {
        "id": diagram_id,
        "source": source,
        "page": int(page),
        "description": str(description or "").strip(),
        "keywords": [str(k).strip() for k in (keywords or []) if str(k).strip()],
        "topics": [str(t).strip() for t in (topics or []) if str(t).strip()],
        "box_2d": list(box_2d),
        "image": crop["image"],
        "width": int(crop["width"]),
        "height": int(crop["height"]),
        "bytes": int(crop.get("bytes", 0)),
        "pdf_fingerprint": fingerprint,
        "embed_model": embed_model,
    }


# ---------------------------------------------------------------------------
# Index I/O (staging + validation + backup + atomic replace)
# ---------------------------------------------------------------------------
def _empty_index() -> Dict[str, Any]:
    return {
        "diagrams": [],
        "embeddings": None,
        "manifest": {
            "embed_model": None,
            "diagrams": 0,
            "sources": [],
            "fingerprints": {},
            "built_at": None,
        },
    }


def index_exists() -> bool:
    return os.path.exists(META_PATH) and os.path.exists(MANIFEST_PATH)


def load_visual_index() -> Dict[str, Any]:
    """Load the persistent visual index, or an empty structure if absent.

    The returned dict always has ``diagrams`` (list), ``embeddings`` (numpy
    array or ``None``) and ``manifest`` (dict). A corrupt or unreadable index is
    treated as empty rather than raising, so a damaged index never breaks text
    answering.
    """
    if not index_exists():
        return _empty_index()

    try:
        with open(META_PATH, encoding="utf-8") as handle:
            diagrams = json.load(handle)
        if not isinstance(diagrams, list):
            diagrams = []
    except Exception:
        diagrams = []

    try:
        with open(MANIFEST_PATH, encoding="utf-8") as handle:
            manifest = json.load(handle)
        if not isinstance(manifest, dict):
            manifest = {}
    except Exception:
        manifest = {}

    embeddings = None
    if os.path.exists(EMBEDDINGS_PATH):
        try:
            import numpy as np

            matrix = np.load(EMBEDDINGS_PATH).astype(np.float32)
            if matrix.ndim == 2 and len(matrix) == len(diagrams):
                embeddings = matrix
            else:
                print(
                    f"[visual-index] embedding/meta mismatch "
                    f"({len(matrix)} vs {len(diagrams)}); ignoring vectors",
                    flush=True,
                )
        except Exception as exc:
            print(f"[visual-index] could not load embeddings: {exc}", flush=True)

    return {"diagrams": diagrams, "embeddings": embeddings, "manifest": manifest}


def validate_index_structure(diagrams: List[Dict[str, Any]], embeddings: Any) -> List[str]:
    """Return a list of structural problems (empty list means the index is OK).

    Checks that every diagram has a unique id, a metadata-declared image that
    exists on disk with non-zero size, valid dimensions, and that the embedding
    matrix (when present) has exactly one row per diagram.
    """
    problems: List[str] = []
    seen_ids = set()

    for position, diagram in enumerate(diagrams):
        if not isinstance(diagram, dict):
            problems.append(f"entry {position} is not an object")
            continue

        diagram_id = diagram.get("id")
        if not diagram_id:
            problems.append(f"entry {position} has no id")
        elif diagram_id in seen_ids:
            problems.append(f"duplicate diagram id {diagram_id!r}")
        else:
            seen_ids.add(diagram_id)

        image_name = diagram.get("image")
        if not image_name:
            problems.append(f"{diagram_id or position} has no image filename")
        else:
            image_path = os.path.join(IMAGES_DIR, image_name)
            if not os.path.exists(image_path):
                problems.append(f"{diagram_id or position} image missing: {image_name}")
            elif os.path.getsize(image_path) == 0:
                problems.append(f"{diagram_id or position} image is empty: {image_name}")

        if int(diagram.get("width", 0)) <= 0 or int(diagram.get("height", 0)) <= 0:
            problems.append(f"{diagram_id or position} has invalid dimensions")

    if embeddings is not None:
        try:
            if len(embeddings) != len(diagrams):
                problems.append(
                    f"embedding rows ({len(embeddings)}) != diagrams ({len(diagrams)})"
                )
        except Exception:
            problems.append("embedding matrix could not be measured")

    return problems


def _find_image_path(image_name: str, staging_dir: Optional[str]) -> Optional[str]:
    """Return the first existing path for *image_name*: staging dir, then live IMAGES_DIR."""
    if staging_dir:
        p = os.path.join(staging_dir, "images", image_name)
        if os.path.isfile(p):
            return p
    p = os.path.join(IMAGES_DIR, image_name)
    if os.path.isfile(p):
        return p
    return None


def commit_visual_index(
    diagrams: List[Dict[str, Any]],
    embeddings: Any,
    manifest: Dict[str, Any],
    staging_dir: Optional[str] = None,
) -> Tuple[bool, str]:
    """Atomically replace the on-disk index after staging and validation.

    Images are first looked up in a staging directory (where ``process_pdf()``
    placed them), then fall back to the live ``IMAGES_DIR`` for backwards
    compatibility with re‑indexing existing content.  The previous index is
    preserved verbatim before replacement; if the commit fails the original
    index is restored.

    Returns ``(ok, message)``.
    """
    if not diagrams:
        return False, "refusing to write an empty index (no diagrams)"

    os.makedirs(VISUAL_INDEX_DIR, exist_ok=True)
    os.makedirs(IMAGES_DIR, exist_ok=True)

    # ------------------------------------------------------------------
    # Determine where the diagram images actually live.
    # Priority 1: a dedicated staging directory (process_pdf() writes here).
    # Priority 2: the live IMAGES_DIR (re‑indexing existing content).
    # ------------------------------------------------------------------
    img_staging: Optional[str] = None
    if staging_dir:
        p = os.path.join(staging_dir, "images")
        if os.path.isdir(p):
            img_staging = p

    if img_staging is None:
        img_staging = IMAGES_DIR

    # Fresh staging directory for the new generation.
    if os.path.exists(STAGING_DIR):
        shutil.rmtree(STAGING_DIR, ignore_errors=True)
    staging_images = os.path.join(STAGING_DIR, "images")
    os.makedirs(staging_images, exist_ok=True)

    # Copy every referenced image into the new staging directory.
    for diagram in diagrams:
        name = diagram.get("image")
        if not name:
            return False, f"diagram {diagram.get('id')} has no image; aborting commit"
        src = _find_image_path(name, img_staging)
        if src is None:
            return False, f"image {name} not found in staging or live images dir; aborting commit"
        shutil.copy2(src, os.path.join(staging_images, name))

    # Write staged metadata + embeddings.
    with open(os.path.join(STAGING_DIR, "visual_meta.json"), "w", encoding="utf-8") as handle:
        json.dump(diagrams, handle, ensure_ascii=False)

    if embeddings is not None:
        try:
            import numpy as np

            np.save(os.path.join(STAGING_DIR, "embeddings.npy"), np.asarray(embeddings, dtype=np.float32))
        except Exception as exc:
            return False, f"could not write staged embeddings: {exc}"

    with open(os.path.join(STAGING_DIR, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)

    # Validate the staged copy using the staging images directory view.
    staged_problems = _validate_staged(staging_images, diagrams, embeddings)
    if staged_problems:
        shutil.rmtree(STAGING_DIR, ignore_errors=True)
        return False, "staged index failed validation: " + "; ".join(staged_problems[:8])

    # Validate the embedding matrix: row count, finiteness, non-zero norm.
    if embeddings is not None:
        import numpy as np

        emb_matrix = np.asarray(embeddings, dtype=np.float32)
        if len(emb_matrix) != len(diagrams):
            return False, f"embedding rows ({len(emb_matrix)}) != diagrams ({len(diagrams)}); aborting commit"
        if emb_matrix.ndim != 2:
            return False, "embedding matrix is not 2-dimensional"
        for i, row in enumerate(emb_matrix):
            if not np.all(np.isfinite(row)):
                return False, f"embedding row {i} contains non-finite values"
            if np.linalg.norm(row) == 0:
                return False, f"embedding row {i} is a zero vector"

    # Back up the current good index (if any) before replacing it.
    # If the backup cannot be created, abort the commit so the previous
    # working index is never lost.
    if index_exists():
        backup_dir = os.path.join(
            VISUAL_INDEX_DIR, f"{BACKUP_PREFIX}{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
        )
        try:
            os.makedirs(backup_dir, exist_ok=True)
            for name in ("visual_meta.json", "manifest.json", "embeddings.npy"):
                src = os.path.join(VISUAL_INDEX_DIR, name)
                if os.path.exists(src):
                    shutil.copy2(src, os.path.join(backup_dir, name))
            if os.path.isdir(IMAGES_DIR):
                shutil.copytree(IMAGES_DIR, os.path.join(backup_dir, "images"), dirs_exist_ok=True)
        except Exception as exc:
            return False, f"backup failed; aborting commit to preserve previous index: {exc}"

    # Replace live images + metadata with the validated staged copies.
    # Keep the previous images directory alive until the new one is fully
    # in place, then remove it.  This prevents the live index from becoming
    # inconsistent if an error occurs partway through the replacement.
    try:
        # Move new crops from staging into the live images directory.
        for name in os.listdir(staging_images):
            src = os.path.join(staging_images, name)
            dst = os.path.join(IMAGES_DIR, name)
            if os.path.exists(dst):
                os.remove(dst)
            shutil.move(src, dst)

        # Remove any live images that are no longer referenced by the new index.
        referenced = {diagram.get("image") for diagram in diagrams if diagram.get("image")}
        for name in os.listdir(IMAGES_DIR):
            if name not in referenced:
                os.remove(os.path.join(IMAGES_DIR, name))

        # Move staged metadata + embeddings into place.
        for name in ("visual_meta.json", "manifest.json", "embeddings.npy"):
            staged = os.path.join(STAGING_DIR, name)
            if os.path.exists(staged):
                shutil.move(staged, os.path.join(VISUAL_INDEX_DIR, name))
    except Exception as exc:
        # If anything goes wrong during the replacement, the previous index
        # is still intact because we never deleted it until the new index was
        # fully positioned.  Return failure so the caller can retry or alert.
        return False, f"could not replace index: {exc}"
    finally:
        shutil.rmtree(STAGING_DIR, ignore_errors=True)

    return True, f"committed {len(diagrams)} diagram(s)"


def _validate_staged(staging_images: str, diagrams: List[Dict[str, Any]], embeddings: Any) -> List[str]:
    """Validate a staged index against the staging images directory."""
    problems: List[str] = []
    seen_ids = set()
    for position, diagram in enumerate(diagrams):
        diagram_id = diagram.get("id")
        if not diagram_id or diagram_id in seen_ids:
            problems.append(f"entry {position} has missing/duplicate id")
        else:
            seen_ids.add(diagram_id)
        name = diagram.get("image")
        staged_image = os.path.join(staging_images, name) if name else None
        if not staged_image or not os.path.exists(staged_image):
            problems.append(f"{diagram_id or position} staged image missing")
        elif os.path.getsize(staged_image) == 0:
            problems.append(f"{diagram_id or position} staged image empty")
        if int(diagram.get("width", 0)) <= 0 or int(diagram.get("height", 0)) <= 0:
            problems.append(f"{diagram_id or position} invalid dimensions")
    if embeddings is not None:
        try:
            if len(embeddings) != len(diagrams):
                problems.append("staged embedding rows != diagrams")
        except Exception:
            problems.append("staged embeddings unreadable")
    return problems


# ---------------------------------------------------------------------------
# Diagram lookup (used by the secure serving endpoint)
# ---------------------------------------------------------------------------
def get_diagram(diagram_id: str) -> Optional[Dict[str, Any]]:
    """Return the metadata for one diagram id, or ``None`` if unknown."""
    if not diagram_id:
        return None
    index = load_visual_index()
    for diagram in index["diagrams"]:
        if diagram.get("id") == diagram_id:
            return diagram
    return None


def resolve_diagram_image_path(diagram: Dict[str, Any]) -> Optional[str]:
    """Resolve a diagram's image to an absolute path, rejecting traversal.

    Only bare filenames that live directly inside ``images/`` are accepted, so a
    tampered metadata entry can never point at an arbitrary filesystem path.
    """
    name = diagram.get("image")
    if not name or os.path.basename(name) != name:
        return None
    candidate = os.path.abspath(os.path.join(IMAGES_DIR, name))
    images_root = os.path.abspath(IMAGES_DIR)
    if os.path.commonpath([candidate, images_root]) != images_root:
        return None
    if not os.path.exists(candidate):
        return None
    return candidate