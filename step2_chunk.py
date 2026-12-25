import re

import numpy as np
from pypdf import PdfReader

try:
    import pymupdf
except Exception:  # pragma: no cover - older PyMuPDF exposes only "fitz"
    try:
        import fitz as pymupdf
    except Exception:
        pymupdf = None

try:
    from rapidocr_onnxruntime import RapidOCR
except Exception:
    RapidOCR = None

CHUNK_SIZE = 900
OVERLAP = 140
MIN_PAGE_WORDS = 12
OCR_DPI = 220

_OCR_ENGINE = None


def _ocr_engine():
    """Build the OCR engine once. Most slide decks in data/ are image-only,
    so this is the difference between an empty index and a usable one."""
    global _OCR_ENGINE
    if _OCR_ENGINE is None and RapidOCR is not None:
        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def _clean(text):
    text = (text or "").replace("\u00ad", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _word_count(text):
    return len(re.findall(r"[A-Za-z]{2,}", text or ""))


def _looks_unreadable(text):
    """True when the extracted text is too sparse or is mostly page numbers,
    which is what pypdf returns for scanned or image-only slides."""
    words = _word_count(text)
    if words < MIN_PAGE_WORDS:
        return True
    letters = len(re.findall(r"[A-Za-z]", text))
    digits = len(re.findall(r"\d", text))
    return letters < 40 and digits > letters


def _pymupdf_text(doc, page_index):
    if doc is None:
        return ""
    try:
        return _clean(doc[page_index].get_text("text"))
    except Exception:
        return ""


def _pymupdf_ocr_text(doc, page_index):
    engine = _ocr_engine()
    if doc is None or engine is None:
        return ""
    try:
        pix = doc[page_index].get_pixmap(dpi=OCR_DPI)
        image = np.ascontiguousarray(
            np.frombuffer(pix.samples, dtype=np.uint8)
            .reshape(pix.height, pix.width, pix.n)[:, :, :3]
        )
        result, _ = engine(image)
        return _clean(" ".join(line[1] for line in result)) if result else ""
    except Exception:
        return ""


def _pypdf_text(path, page_index):
    try:
        page = PdfReader(path).pages[page_index]
        return _clean(page.extract_text() or "")
    except Exception:
        return ""


def load_pdf(path):
    """Return a list of (page_number, text) tuples, OCR-ing pages that have no
    usable embedded text layer. Both text layers are compared and the richer
    one wins, so scanned slides are never silently dropped from the index."""
    doc = pymupdf.open(path) if pymupdf is not None else None
    try:
        page_total = len(doc) if doc is not None else len(PdfReader(path).pages)
        pages = []
        for index in range(page_total):
            text = _pymupdf_text(doc, index)
            if not text or _looks_unreadable(text):
                fallback = _pypdf_text(path, index)
                if _word_count(fallback) > _word_count(text):
                    text = fallback
            if _looks_unreadable(text):
                ocr_text = _pymupdf_ocr_text(doc, index)
                if _word_count(ocr_text) > _word_count(text):
                    text = ocr_text
            text = _clean(text)
            if text:
                pages.append((index + 1, text))
        return pages
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass


def _split_sentences(text):
    """Split text into sentence-like units, keeping paragraph breaks intact."""
    parts = re.split(r"(?<=[.!?;:])\s+|\n+", text)
    return [part.strip() for part in parts if part.strip()]


def _split_paragraphs(text):
    """Split text into paragraphs on blank lines, preserving order."""
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


# Explicit heading signals: numbered sections, unit/chapter labels.
# These are strong, reliable indicators that a line is a section heading.
_HEADING_PATTERNS = [
    # Numbered headings: "1.", "1.1", "4.2.3"; Roman numerals "I.", "III.".
    # Single-letter headings require an actual marker: "A)", "B.", etc.
    # A bare capital letter starting a normal sentence (e.g. "A diode...") is
    # NOT a heading.
    re.compile(r"^(?:\d{1,3}(?:\.\d{1,3})*|[IVXLCDM]+|[A-Z][\.\)])[\.\)]?\s+\S"),
    # Unit/chapter/section/part/appendix/module labels.
    re.compile(r"^\s*(UNIT|CHAPTER|SECTION|PART|APPENDIX|MODULE)\b", re.IGNORECASE),
]


def _is_heading(line):
    """Conservative heading detection.

    A line is treated as a heading only when it has an explicit heading
    signal (numbering, unit/chapter label) or is strongly title-like
    (mostly uppercase, short, no sentence-terminating punctuation).

    Short ordinary sentences are preserved as content and never discarded
    merely for being short. Uppercase ratio is supporting evidence, not the
    sole criterion.
    """
    line = line.strip()
    if not line:
        return False
    if len(line) > 120:
        return False
    # A line ending in sentence-terminating punctuation is ordinary content,
    # not a heading.
    if line.endswith((".", "!", "?", ";", ":")):
        return False
    letters = re.findall(r"[A-Za-z]", line)
    if not letters:
        return False
    # Explicit numbering / section labels are strong heading signals.
    for pat in _HEADING_PATTERNS:
        if pat.search(line):
            return True
    # Uppercase ratio is supporting evidence only: require strongly
    # title-like formatting (most letters uppercase, short line, and more
    # than a tiny ambiguous token such as "OK" or "NO").
    upper_ratio = sum(1 for c in letters if c.isupper()) / len(letters)
    return upper_ratio > 0.8 and 4 <= len(line) <= 80


def _sentence_aligned_overlap(text, max_chars):
    """Return up to ``max_chars`` from the end of ``text``, aligned to whole
    sentences and whole words so overlap never splits a word.

    Sentence alignment is preferred so overlap starts at a natural boundary.
    If sentence alignment yields very little context, fall back to whole-word
    alignment so the overlap remains meaningful (around 120-150 chars).
    """
    if max_chars <= 0 or not text:
        return ""
    min_meaningful = 90

    # 1. Sentence-aligned: take whole sentences from the end up to max_chars.
    sentences = _split_sentences(text)
    taken = ""
    for s in reversed(sentences):
        cand = f"{s} {taken}".strip() if taken else s
        if len(cand) <= max_chars:
            taken = cand
        else:
            break
    taken = taken.strip()
    if len(taken) >= min_meaningful:
        return taken

    # 2. Whole-word fallback: take whole words from the end up to max_chars.
    words = text.split()
    taken_words = []
    cur = 0
    for w in reversed(words):
        add = len(w) + (1 if taken_words else 0)
        if cur + add > max_chars:
            break
        taken_words.append(w)
        cur += add
    return " ".join(reversed(taken_words)).strip()


def _split_long_sentence(sentence, chunk_size, overlap):
    """Split a sentence longer than ``chunk_size`` at word boundaries.

    Consecutive pieces share a small word-aligned overlap. A single word that
    exceeds ``chunk_size`` is emitted whole (words are never split).
    """
    words = sentence.split()
    if not words:
        return []
    pieces = []
    i = 0
    while i < len(words):
        piece_words = []
        cur_len = 0
        started = i
        while i < len(words):
            w = words[i]
            add = len(w) + (1 if piece_words else 0)
            if cur_len + add > chunk_size and piece_words:
                break
            piece_words.append(w)
            cur_len += add
            i += 1
        if not piece_words:
            piece_words = [words[i]]
            i += 1
        pieces.append(" ".join(piece_words))
        if i >= len(words):
            break
        # Advance start by (piece length - overlap words) for next piece.
        overlap_words = 0
        acc = 0
        for w in reversed(piece_words):
            if acc + len(w) + 1 > overlap:
                break
            acc += len(w) + 1
            overlap_words += 1
        i = max(started + 1, i - overlap_words)
    return pieces



def _chunk_page_text(text, source, page_num, chunk_size, overlap, carried_heading):
    """Split a single page's text into sentence-aligned overlapping chunks.

    Every chunk belongs to exactly one page (``page_num``) so page metadata is
    never ambiguous. Headings are attached to the content they introduce on
    the same page, exactly once. A heading found at the end of a page with no
    following content is carried to the next page. No heading text is silently
    discarded and no heading is prepended twice.

    Returns (chunks, heading) where ``heading`` is a heading to carry to the
    next page (or None).
    """
    chunks = []
    new_heading = None

    paragraphs = _split_paragraphs(text)
    units = []  # list of sentence texts
    pending_heading = carried_heading

    for para in paragraphs:
        if "\n" not in para and _is_heading(para):
            # A heading with no intervening content: flush any carried heading
            # so it is not lost, then adopt the newest heading as the one to
            # carry forward / attach to following content.
            if pending_heading is not None:
                chunks.append(
                    {"text": pending_heading, "source": source, "page": page_num}
                )
            pending_heading = para
            continue
        for sentence in _split_sentences(para):
            if pending_heading:
                sentence = f"{pending_heading} {sentence}"
                pending_heading = None
            units.append(sentence)

    # Carry forward a heading that had no content to attach to on this page.
    if pending_heading is not None:
        new_heading = pending_heading

    buffer = ""
    for sentence in units:
        if len(sentence) > chunk_size:
            if buffer:
                chunks.append({"text": buffer.strip(), "source": source, "page": page_num})
                buffer = ""
            pieces = _split_long_sentence(sentence, chunk_size, overlap)
            for idx, piece in enumerate(pieces):
                if idx < len(pieces) - 1:
                    chunks.append({"text": piece.strip(), "source": source, "page": page_num})
                else:
                    buffer = piece.strip()
            continue
        candidate = f"{buffer} {sentence}".strip() if buffer else sentence
        if len(candidate) <= chunk_size:
            buffer = candidate
            continue
        if buffer:
            chunks.append({"text": buffer.strip(), "source": source, "page": page_num})
        ov = _sentence_aligned_overlap(buffer, overlap)
        buffer = f"{ov} {sentence}".strip() if ov else sentence
    if buffer.strip():
        chunks.append({"text": buffer.strip(), "source": source, "page": page_num})
    return chunks, new_heading


def chunk_pages(pages, source, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    """Split page text into overlapping, sentence-aligned chunks so a retrieval
    hit never starts or ends in the middle of a word.

    Each page is chunked independently so every chunk keeps its original page
    number. A sentence-aligned overlap (about 120-150 chars) is shared between
    consecutive chunks within a page, and the most recent section heading is
    carried into the first chunk of the next page to preserve context across
    page boundaries. Headings are attached to the content they introduce and
    are never silently discarded.
    """
    chunks = []
    last_heading = None
    last_page_num = None
    for page_num, text in pages:
        text = _clean(text)
        if not text:
            continue
        last_page_num = page_num
        page_chunks, last_heading = _chunk_page_text(
            text, source, page_num, chunk_size, overlap, last_heading
        )
        chunks.extend(page_chunks)
    # Emit any heading left dangling at the end of the document so it is
    # never silently dropped.
    if last_heading and last_page_num is not None:
        chunks.append({"text": last_heading, "source": source, "page": last_page_num})
    return chunks


if __name__ == "__main__":
    import glob
    import os

    for path in sorted(glob.glob("data/*.pdf")):
        pages = load_pdf(path)
        chunks = chunk_pages(pages, source=os.path.basename(path))
        chars = sum(len(text) for _, text in pages)
        print(f"{os.path.basename(path)}: {len(pages)} pages, {chars} chars, {len(chunks)} chunks")
