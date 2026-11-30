from pypdf import PdfReader
import numpy as np, os

try:
    import fitz
    from rapidocr_onnxruntime import RapidOCR
    HAS_RAPIDOCR = True
except Exception:
    HAS_RAPIDOCR = False

CHUNK_SIZE = 800
OVERLAP = 150


def _extract_text_from_page(pdf_path, page_num) -> str:
    """Extract text from a page; if empty or noise, fall back to RapidOCR."""
    # First try with pypdf
    reader = PdfReader(pdf_path)
    page = reader.pages[page_num - 1]
    text = (page.extract_text() or "").strip()

    # If text is empty or very short (likely just page numbers/noise), try OCR with PyMuPDF
    if (not text or len(text) < 20 or text.isdigit() or len(text.split()) <= 3) and HAS_RAPIDOCR:
        try:
            doc = fitz.open(pdf_path)
            mupdf_page = doc[page_num - 1]
            pix = mupdf_page.get_pixmap(dpi=300)
            img = np.ascontiguousarray(
                np.frombuffer(pix.samples, dtype=np.uint8)
                .reshape(pix.height, pix.width, pix.n)[:, :, :3]
            )
            result, _ = RapidOCR()(img)
            lines = " ".join([x[1] for x in result]) if result else ""
            doc.close()
            if lines.strip():
                return " ".join(lines.split())
        except Exception:
            pass
        # If OCR also fails or unavailable, return the original text anyway
        return text

    return text


def load_pdf(path):
    """Return a list of (page_number, text) tuples.

    For PDFs with real selectable text, extracts normally. For scanned/image-only
    PDFs, falls back to RapidOCR to recover the content.
    """
    pages = []
    for i in range(1, len(PdfReader(path).pages) + 1):
        text = _extract_text_from_page(path, i)
        text = " ".join(text.split())  # collapse extra whitespace and newlines
        if text:
            pages.append((i, text))
    return pages


def chunk_pages(pages, source):
    """Split page text into overlapping chunks, keeping page and source info."""
    chunks = []
    for page_num, text in pages:
        start = 0
        while start < len(text):
            piece = text[start:start + CHUNK_SIZE]
            chunks.append({
                "text": piece,
                "source": source,
                "page": page_num,
            })
            start += CHUNK_SIZE - OVERLAP
    return chunks


if __name__ == "__main__":
    import glob, os
    for path in sorted(glob.glob("data/*.pdf")):
        pages = load_pdf(path)
        chunks = chunk_pages(pages, source=os.path.basename(path))
        print(f"{os.path.basename(path)}: {len(pages)} pages, {len(chunks)} chunks")