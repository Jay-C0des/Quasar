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
# Crops and commit transactions must never share a directory: the commit
# routine is allowed to recreate its own transaction directory, but it must
# never delete images that process_pdf() has just generated.
CROP_STAGING_DIR = os.path.join(VISUAL_INDEX_DIR, ".crop_staging")
COMMIT_STAGING_DIR = os.path.join(VISUAL_INDEX_DIR, ".commit_staging")
_DEFAULT_COMMIT_STAGING_DIR = os.path.join(BASE_DIR, "visual_index", ".commit_staging")
# Backwards-compatible alias for older local tooling and existing tests.
STAGING_DIR = COMMIT_STAGING_DIR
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
# Extra whitespace around Gemini's detected box keeps edge labels and symbols
# from being clipped. Values use the same 0-1000 normalized page coordinate
# system as Gemini's box_2d output. A modest vertical margin is intentional: it
# protects labels such as |0> and |1> that often sit just outside the sphere.
CROP_PADDING_X = 12
CROP_PADDING_Y = 20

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


def expand_normalized_box(
    box_2d: List[int],
    pad_x: int = CROP_PADDING_X,
    pad_y: int = CROP_PADDING_Y,
) -> List[int]:
    """Expand a normalized [ymin, xmin, ymax, xmax] box with page-safe padding.

    The result is clamped to the page's 0-1000 coordinate range. Padding is
    intentionally applied after validating Gemini's original detection, so a
    slightly expanded crop is not rejected as an oversized detection.
    """
    ymin, xmin, ymax, xmax = box_2d
    return [
        max(0, ymin - pad_y),
        max(0, xmin - pad_x),
        min(1000, ymax + pad_y),
        min(1000, xmax + pad_x),
    ]


def normalized_box_to_rect(box_2d: List[int], page: Any):
    """Convert a normalized box to a PyMuPDF ``Rect``."""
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

    # Gemini's boxes are often tight around the visible object. Expand them a
    # little before rendering so labels at the top/bottom or sides are retained.
    padded_box = expand_normalized_box(clean)
    clip = normalized_box_to_rect(padded_box, page)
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
        "box_2d": padded_box,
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


def _find_image_path(image_name: str, crop_images_dir: Optional[str]) -> Optional[str]:
    """Find an image in the direct crop-images directory, then the live index.

    ``crop_images_dir`` is the directory that directly contains PNG files. It
    is deliberately NOT a staging root; appending another ``images`` segment
    here was the source of the previous ``images/images`` path bug.
    """
    if not image_name or os.path.basename(image_name) != image_name:
        return None
    if crop_images_dir:
        candidate = os.path.join(crop_images_dir, image_name)
        if os.path.isfile(candidate) and os.path.getsize(candidate) > 0:
            return candidate
    live_candidate = os.path.join(IMAGES_DIR, image_name)
    if os.path.isfile(live_candidate) and os.path.getsize(live_candidate) > 0:
        return live_candidate
    return None


def _get_commit_staging_dir() -> str:
    """Resolve the transaction root while respecting legacy test overrides."""
    if os.path.abspath(COMMIT_STAGING_DIR) != os.path.abspath(_DEFAULT_COMMIT_STAGING_DIR):
        return COMMIT_STAGING_DIR
    if os.path.abspath(STAGING_DIR) != os.path.abspath(_DEFAULT_COMMIT_STAGING_DIR):
        # Older tests/tools patched STAGING_DIR directly. Honour that override.
        return STAGING_DIR
    return os.path.join(VISUAL_INDEX_DIR, ".commit_staging")


def _restore_previous_index(
    backup_dir: Optional[str],
    previous_files: Dict[str, bool],
    previous_images: bool,
) -> List[str]:
    """Restore the pre-commit state. Return any restoration errors."""
    errors: List[str] = []
    os.makedirs(VISUAL_INDEX_DIR, exist_ok=True)

    for filename, existed_before in previous_files.items():
        destination = os.path.join(VISUAL_INDEX_DIR, filename)
        if existed_before:
            source = os.path.join(backup_dir or "", filename)
            if not backup_dir or not os.path.isfile(source):
                errors.append(f"backup missing {filename}")
                continue
            restore_path = destination + ".restore_tmp"
            try:
                shutil.copy2(source, restore_path)
                os.replace(restore_path, destination)
            except Exception as exc:  # pragma: no cover - defensive recovery path
                errors.append(f"could not restore {filename}: {exc}")
                try:
                    if os.path.exists(restore_path):
                        os.remove(restore_path)
                except OSError:
                    pass
        else:
            try:
                if os.path.exists(destination):
                    os.remove(destination)
            except Exception as exc:  # pragma: no cover - defensive recovery path
                errors.append(f"could not remove newly-created {filename}: {exc}")

    if previous_images:
        backup_images = os.path.join(backup_dir or "", "images")
        if not backup_dir or not os.path.isdir(backup_images):
            errors.append("backup missing images/")
        else:
            restore_images = os.path.join(
                VISUAL_INDEX_DIR, f".images_restore_{os.getpid()}_{time.time_ns()}"
            )
            try:
                shutil.copytree(backup_images, restore_images)
                if os.path.isdir(IMAGES_DIR):
                    shutil.rmtree(IMAGES_DIR)
                elif os.path.exists(IMAGES_DIR):
                    os.remove(IMAGES_DIR)
                os.replace(restore_images, IMAGES_DIR)
            except Exception as exc:  # pragma: no cover - defensive recovery path
                errors.append(f"could not restore images/: {exc}")
                try:
                    if os.path.isdir(restore_images):
                        shutil.rmtree(restore_images)
                except OSError:
                    pass
    else:
        try:
            if os.path.isdir(IMAGES_DIR):
                shutil.rmtree(IMAGES_DIR)
            elif os.path.exists(IMAGES_DIR):
                os.remove(IMAGES_DIR)
        except Exception as exc:  # pragma: no cover - defensive recovery path
            errors.append(f"could not remove newly-created images/: {exc}")

    return errors


def commit_visual_index(
    diagrams: List[Dict[str, Any]],
    embeddings: Any,
    manifest: Dict[str, Any],
    crop_images_dir: Optional[str] = None,
    *,
    staging_dir: Optional[str] = None,
) -> Tuple[bool, str]:
    """Validate and install a complete visual-index generation.

    ``crop_images_dir`` points directly to the directory containing newly
    generated crop files. Existing, unchanged images are resolved from the
    live ``IMAGES_DIR``. Transaction staging lives separately under
    ``COMMIT_STAGING_DIR`` and is never allowed to delete crop staging.

    A timestamped backup is retained. If installation fails after the live
    index has been touched, the prior files and images are restored from it.
    """
    # Backwards compatibility for older local callers that supplied the crop
    # staging ROOT as ``staging_dir``. New callers must pass the direct folder
    # of PNG files through ``crop_images_dir``.
    if staging_dir is not None:
        if crop_images_dir is not None:
            return False, "pass crop_images_dir or legacy staging_dir, not both"
        legacy_images = os.path.join(staging_dir, "images")
        crop_images_dir = legacy_images if os.path.isdir(legacy_images) else staging_dir

    if not diagrams:
        return False, "refusing to write an empty index (no diagrams)"

    if not isinstance(manifest, dict):
        return False, "manifest must be a dictionary"
    if manifest.get("diagrams") not in (None, len(diagrams)):
        return False, "manifest diagram count does not match metadata"

    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - numpy is a project dependency
        return False, f"NumPy is required to commit the visual index: {exc}"

    embedding_matrix = None
    if embeddings is not None:
        try:
            embedding_matrix = np.asarray(embeddings, dtype=np.float32)
        except Exception as exc:
            return False, f"could not convert embeddings to float32: {exc}"
        if embedding_matrix.ndim != 2:
            return False, "embedding matrix is not 2-dimensional"
        if embedding_matrix.shape[0] != len(diagrams):
            return False, (
                f"embedding rows ({embedding_matrix.shape[0]}) != "
                f"diagrams ({len(diagrams)}); aborting commit"
            )
        if not np.all(np.isfinite(embedding_matrix)):
            return False, "embedding matrix contains non-finite values"
        if np.any(np.linalg.norm(embedding_matrix, axis=1) == 0):
            return False, "embedding matrix contains a zero vector"

    os.makedirs(VISUAL_INDEX_DIR, exist_ok=True)
    commit_staging_root = _get_commit_staging_dir()
    os.makedirs(commit_staging_root, exist_ok=True)

    # Allocate a unique transaction directory. Never remove CROP_STAGING_DIR
    # or the caller-provided crop_images_dir while preparing this transaction.
    transaction_dir = os.path.join(
        commit_staging_root, f"txn_{os.getpid()}_{time.time_ns()}"
    )
    staging_images = os.path.join(transaction_dir, "images")
    os.makedirs(staging_images, exist_ok=False)

    transaction_ready = False
    backup_dir: Optional[str] = None
    installed_started = False
    rollback_succeeded = False
    metadata_names = ("visual_meta.json", "manifest.json", "embeddings.npy")
    previous_files = {
        name: os.path.isfile(os.path.join(VISUAL_INDEX_DIR, name))
        for name in metadata_names
    }
    previous_images = os.path.isdir(IMAGES_DIR)
    had_previous_state = any(previous_files.values()) or previous_images

    try:
        # Stage every referenced image from crop staging or the existing live
        # image directory. This supports single-PDF updates that retain images
        # from all other indexed PDFs.
        for position, diagram in enumerate(diagrams):
            if not isinstance(diagram, dict):
                return False, f"diagram entry {position} is not an object"
            name = diagram.get("image")
            if not name or os.path.basename(str(name)) != str(name):
                return False, f"diagram {diagram.get('id', position)} has an invalid image filename"
            source_path = _find_image_path(str(name), crop_images_dir)
            if source_path is None:
                return False, (
                    f"image {name} not found in crop staging "
                    f"({crop_images_dir}) or live images dir"
                )
            shutil.copy2(source_path, os.path.join(staging_images, str(name)))

        staged_meta = os.path.join(transaction_dir, "visual_meta.json")
        staged_manifest = os.path.join(transaction_dir, "manifest.json")
        with open(staged_meta, "w", encoding="utf-8") as handle:
            json.dump(diagrams, handle, ensure_ascii=False)
        with open(staged_manifest, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2)
        if embedding_matrix is not None:
            np.save(os.path.join(transaction_dir, "embeddings.npy"), embedding_matrix)

        staged_problems = _validate_staged(staging_images, diagrams, embedding_matrix)
        if staged_problems:
            return False, "staged index failed validation: " + "; ".join(staged_problems[:8])

        # Back up every existing component before touching the live index.
        if had_previous_state:
            backup_dir = os.path.join(
                VISUAL_INDEX_DIR,
                f"{BACKUP_PREFIX}{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{time.time_ns()}"
            )
            os.makedirs(backup_dir, exist_ok=False)
            for name, existed in previous_files.items():
                if existed:
                    shutil.copy2(
                        os.path.join(VISUAL_INDEX_DIR, name),
                        os.path.join(backup_dir, name),
                    )
            if previous_images:
                shutil.copytree(IMAGES_DIR, os.path.join(backup_dir, "images"))

        # Install the new images as a directory swap, then replace metadata.
        # If any step fails, _restore_previous_index() reinstates the backup.
        installed_started = True
        previous_images_in_txn = os.path.join(transaction_dir, "previous_images")
        if os.path.isdir(IMAGES_DIR):
            os.replace(IMAGES_DIR, previous_images_in_txn)
        elif os.path.exists(IMAGES_DIR):
            os.remove(IMAGES_DIR)
        os.replace(staging_images, IMAGES_DIR)

        for name in metadata_names:
            staged_file = os.path.join(transaction_dir, name)
            live_file = os.path.join(VISUAL_INDEX_DIR, name)
            if os.path.isfile(staged_file):
                os.replace(staged_file, live_file)
            elif os.path.exists(live_file):
                os.remove(live_file)

        # Verify the installed generation against its live paths before
        # reporting success.
        live_problems = validate_index_structure(diagrams, embedding_matrix)
        if live_problems:
            raise RuntimeError(
                "installed index failed validation: " + "; ".join(live_problems[:8])
            )
        transaction_ready = True
        return True, f"committed {len(diagrams)} diagram(s)"

    except Exception as exc:
        if installed_started:
            restore_errors = _restore_previous_index(
                backup_dir, previous_files, previous_images
            )
            if restore_errors:
                return False, (
                    f"commit failed: {exc}; rollback also reported: "
                    + "; ".join(restore_errors)
                    + (f"; backup retained at {backup_dir}" if backup_dir else "")
                )
            rollback_succeeded = True
        return False, f"could not commit visual index: {exc}"
    finally:
        # Do not delete the crop directory here. The builder owns it and only
        # removes it after this function returns success. Keep transaction data
        # when rollback itself fails so the failure can be diagnosed.
        if transaction_ready or not installed_started or rollback_succeeded:
            shutil.rmtree(transaction_dir, ignore_errors=True)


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