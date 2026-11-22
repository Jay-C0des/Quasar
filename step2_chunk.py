from pypdf import PdfReader

CHUNK_SIZE = 800
OVERLAP = 150

def load_pdf(path):
    """Return a list of (page_number, text) tuples."""
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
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
    path = "data/unit1_semiconductor.pdf"
    pages = load_pdf(path)
    chunks = chunk_pages(pages, source="unit1_semiconductor.pdf")

    print("Pages with text:", len(pages))
    print("Total chunks:", len(chunks))
    print("\n--- First chunk ---")
    print(chunks[0])
    print("\n--- Chunk 5 (check overlap) ---")
    print(chunks[5])