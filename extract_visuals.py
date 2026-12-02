"""Extract visual elements (charts, diagrams, graphs, tables) and raw embedded
images from PDF files.

Two independent features are provided:

* Feature A - AI-guided cropping (uses the Google Gemini API):
    Upload the PDF to the Gemini Files API, ask ``gemini-2.5-flash`` to locate
    every meaningful visual and return a normalised bounding box for each one,
    then render high-DPI cropped PNGs locally with PyMuPDF.

* Feature B - raw embedded image extraction (no API quota used):
    Walk every page with PyMuPDF and dump the original raster images embedded in
    the PDF using their native file extensions.

Both features write into a configurable output directory (default
``./output_images/``) and print a summary of the files that were saved.

Usage:
    python extract_visuals.py document.pdf                 # both features
    python extract_visuals.py document.pdf --mode ai       # AI cropping only
    python extract_visuals.py document.pdf --mode embedded # raw extraction only
    python extract_visuals.py document.pdf --output ./out --model gemini-2.5-flash

The ``GEMINI_API_KEY`` environment variable is required for Feature A only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import List, Union

import pymupdf
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

DEFAULT_MODEL = "gemini-3.6-flash"
DEFAULT_OUTPUT_DIR = "./output_images"
# Normalized coordinate scale used by Gemini's box_2d convention.
BOX_SCALE = 1000


class VisualElement(BaseModel):
    """A single visual element located inside a PDF page."""

    page_number: int = Field(
        description="1-indexed page number where the visual appears."
    )
    description: str = Field(
        description="Short description of the visual (e.g. 'semiconductor laser energy-band diagram')."
    )
    box_2d: List[int] = Field(
        description=(
            "Bounding box as [ymin, xmin, ymax, xmax], each value normalized "
            "to the 0-1000 scale relative to the page dimensions."
        )
    )


def _get_client() -> genai.Client:
    """Build a Gemini client from the ``GEMINI_API_KEY`` environment variable."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit(
            "GEMINI_API_KEY is not set. Add it to your environment or a .env file."
        )
    return genai.Client(api_key=api_key)


def _ensure_output_dir(output_dir: Union[str, Path]) -> Path:
    """Create the output directory if needed and return it as a ``Path``."""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _normalized_box_to_rect(box_2d: List[int], page: pymupdf.Page) -> pymupdf.Rect:
    """Convert a normalized ``[ymin, xmin, ymax, xmax]`` box to a page rect."""
    ymin, xmin, ymax, xmax = box_2d
    width, height = page.rect.width, page.rect.height
    return pymupdf.Rect(
        (xmin / BOX_SCALE) * width,
        (ymin / BOX_SCALE) * height,
        (xmax / BOX_SCALE) * width,
        (ymax / BOX_SCALE) * height,
    )


def detect_visuals_with_ai(
    pdf_path: Union[str, Path],
    model: str = DEFAULT_MODEL,
) -> List[VisualElement]:
    """Locate meaningful visuals in a PDF and return their bounding boxes.

    This is the reusable detection core shared by the command-line cropper
    (:func:`extract_visuals_with_ai`) and the persistent visual index
    (``build_visual_index.py``). The PDF is uploaded to the Gemini Files API,
    ``model`` returns a JSON list of :class:`VisualElement` objects, and the
    uploaded file is always deleted afterwards so it never lingers in the Files
    API. No images are written here; callers decide what to do with the boxes.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    client = _get_client()

    print(f"Uploading {pdf_path.name} to the Gemini Files API...")
    uploaded = client.files.upload(file=str(pdf_path))

    elements: List[VisualElement] = []
    try:
        prompt = (
            "Analyse every page of this PDF and identify each meaningful visual "
            "element: charts, graphs, diagrams, illustrations and tables. For each "
            "one return its 1-indexed page number, a short description, and a "
            "normalized bounding box [ymin, xmin, ymax, xmax] on a 0-1000 scale. "
            "Return a JSON array. Ignore plain text paragraphs and page numbers."
        )
        # Retry transient 503/429 spikes from the free tier a few times before
        # giving up, so a momentary demand spike does not abort a long build.
        response = None
        last_exc = None
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=[uploaded, prompt],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=list[VisualElement],
                    ),
                )
                break
            except Exception as exc:  # noqa: BLE001 - transient API errors
                last_exc = exc
                detail = str(exc).lower()
                if attempt < 2 and ("503" in detail or "429" in detail or "unavailable" in detail):
                    wait = 5.0 * (attempt + 1)
                    print(f"  [retry] detection attempt {attempt + 1} failed ({type(exc).__name__}); waiting {wait:.0f}s", flush=True)
                    time.sleep(wait)
                    continue
                raise
        if response is None:  # pragma: no cover - defensive
            raise last_exc

        parsed = response.parsed
        if isinstance(parsed, VisualElement):
            elements = [parsed]
        elif isinstance(parsed, list):
            elements = [e for e in parsed if isinstance(e, VisualElement)]

        # Some multimodal models ignore the response schema and return JSON in
        # the text body; fall back to parsing it so detection still succeeds.
        if not elements:
            raw = (getattr(response, "text", "") or "").strip()
            if raw:
                try:
                    data = json.loads(raw)
                except Exception:
                    data = None
                if isinstance(data, dict):
                    data = [data]
                if isinstance(data, list):
                    for item in data:
                        if not isinstance(item, dict):
                            continue
                        try:
                            elements.append(VisualElement(**item))
                        except Exception:
                            continue
    finally:
        try:
            client.files.delete(name=uploaded.name)
            print(f"Deleted uploaded file {uploaded.name} from the Files API.")
        except Exception as exc:  # pragma: no cover - best-effort cleanup
            print(f"  warning: could not delete uploaded file: {exc}")

    return elements


def extract_visuals_with_ai(
    pdf_path: Union[str, Path],
    output_dir: Union[str, Path] = DEFAULT_OUTPUT_DIR,
    model: str = DEFAULT_MODEL,
    zoom: float = 2.0,
) -> List[Path]:
    """Locate and crop charts/diagrams/tables using Gemini (Feature A).

    A thin wrapper around :func:`detect_visuals_with_ai` that renders each
    detected element to a high-DPI cropped PNG. Kept for backwards
    compatibility with the original command-line behaviour.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    out_dir = _ensure_output_dir(output_dir)
    elements = detect_visuals_with_ai(pdf_path, model=model)

    saved: List[Path] = []
    if not elements:
        print("Gemini returned no visual elements.")
        return saved

    doc = pymupdf.open(str(pdf_path))
    try:
        for index, element in enumerate(elements, start=1):
            if not (1 <= element.page_number <= len(doc)):
                print(f"  skipping {element.description!r}: page {element.page_number} out of range")
                continue
            page = doc[element.page_number - 1]
            clip = _normalized_box_to_rect(element.box_2d, page)
            pix = page.get_pixmap(clip=clip, matrix=pymupdf.Matrix(zoom, zoom))
            out_path = out_dir / f"visual_p{element.page_number}_{index}.png"
            pix.save(str(out_path))
            saved.append(out_path)
            print(f"  saved {out_path.name}  <- {element.description}")
    finally:
        doc.close()

    return saved


def extract_embedded_images(
    pdf_path: Union[str, Path],
    output_dir: Union[str, Path] = DEFAULT_OUTPUT_DIR,
) -> List[Path]:
    """Dump every raw raster image embedded in the PDF (Feature B, no API use)."""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    out_dir = _ensure_output_dir(output_dir)
    saved: List[Path] = []

    doc = pymupdf.open(str(pdf_path))
    try:
        for page_index in range(len(doc)):
            images = doc[page_index].get_images(full=True)
            for image_index, image in enumerate(images, start=1):
                xref = image[0]
                try:
                    base = doc.extract_image(xref)
                except Exception as exc:
                    print(f"  warning: could not extract image on page {page_index + 1}: {exc}")
                    continue
                ext = base.get("ext", "png")
                out_path = out_dir / f"embedded_p{page_index + 1}_{image_index}.{ext}"
                out_path.write_bytes(base["image"])
                saved.append(out_path)
    finally:
        doc.close()

    return saved


def _print_summary(title: str, files: List[Path], output_dir: Union[str, Path]) -> None:
    location = f" to {output_dir}" if files else ""
    print(f"\n{title}: {len(files)} file(s) saved{location}")
    for path in files:
        print(f"  - {path}")


def main(argv: Union[List[str], None] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract visual elements and embedded images from a PDF."
    )
    parser.add_argument("pdf", help="Path to the source PDF file.")
    parser.add_argument(
        "--mode",
        choices=["ai", "embedded", "both"],
        default="both",
        help="Which feature to run (default: both).",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Gemini model for AI cropping (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--zoom",
        type=float,
        default=2.0,
        help="Render zoom factor for cropped images (default: 2.0).",
    )
    args = parser.parse_args(argv)

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        print(f"Error: file not found: {pdf_path}", file=sys.stderr)
        return 1

    if args.mode in ("ai", "both"):
        try:
            ai_files = extract_visuals_with_ai(
                pdf_path, output_dir=args.output, model=args.model, zoom=args.zoom
            )
            _print_summary("AI-guided visual crops", ai_files, args.output)
        except SystemExit as exc:
            print(str(exc), file=sys.stderr)
            return 1
        except Exception as exc:
            print(f"AI cropping failed: {type(exc).__name__}: {exc}", file=sys.stderr)

    if args.mode in ("embedded", "both"):
        try:
            embedded_files = extract_embedded_images(pdf_path, output_dir=args.output)
            _print_summary("Raw embedded images", embedded_files, args.output)
        except Exception as exc:
            print(f"Embedded image extraction failed: {type(exc).__name__}: {exc}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())