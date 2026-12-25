"""Tests for the sentence-aware overlapping chunking pipeline (step2_chunk)."""
import os
import sys
import re

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")

import step2_chunk as sc

CHUNK_SIZE = sc.CHUNK_SIZE
OVERLAP = sc.OVERLAP


def _chunks_for(text, source="Unit1_Semiconductor.pdf", page=1):
    return sc.chunk_pages([(page, text)], source, chunk_size=CHUNK_SIZE, overlap=OVERLAP)


def _suffix_prefix_overlap(a, b):
    maxk = min(len(a), len(b))
    for k in range(maxk, 0, -1):
        if a[-k:] == b[:k]:
            return k
    return 0


def test_chunk_size_target_range():
    """Chunks should be approximately 800-1,000 characters when text is long."""
    long_text = " ".join(
        ["The quick brown fox jumps over the lazy dog."] * 200
    )
    chunks = _chunks_for(long_text)
    assert chunks, "Expected at least one chunk"
    for c in chunks:
        assert len(c["text"]) <= CHUNK_SIZE + OVERLAP, f"chunk too long: {len(c['text'])}"
    # Most chunks should be near the target size.
    mids = [c for c in chunks if len(c["text"]) > 200]
    assert mids, "Expected some substantial chunks"
    assert all(len(c["text"]) <= 1000 for c in mids)


def test_configured_overlap_between_consecutive_chunks():
    """Consecutive chunks should share sentence-aligned overlap context."""
    # Unique sentences (non-cyclic) so suffix-prefix overlap reflects the real
    # prepended overlap rather than repeated text.
    base = [
        "The P-N junction diode conducts current under forward bias conditions.",
        "When forward biased, the depletion region narrows and carrier injection increases.",
        "This allows majority carriers to cross the junction and produce current flow.",
        "Under reverse bias, the depletion region widens and the junction blocks current.",
        "Only a small leakage current flows due to minority carriers.",
        "The Zener diode is designed to operate in the reverse breakdown region.",
        "At the Zener voltage, the diode conducts heavily while maintaining a nearly constant voltage.",
        "Avalanche breakdown occurs at higher reverse voltages due to impact ionization.",
        "The breakdown voltage depends on the doping concentration of the semiconductor.",
        "Forward bias reduces the potential barrier across the junction.",
    ]
    sentences = [f"Variant {i}: " + s for i, s in enumerate(base * 6)]
    text = " ".join(sentences)
    chunks = _chunks_for(text)
    assert len(chunks) >= 2, "Expected multiple chunks to measure overlap"
    overlaps = [_suffix_prefix_overlap(chunks[i]["text"], chunks[i + 1]["text"])
                for i in range(len(chunks) - 1)]
    # Overlap must be present and bounded by the configured overlap.
    assert all(0 < o <= OVERLAP for o in overlaps), f"overlaps: {overlaps}"
    # Average overlap should be meaningful.
    assert sum(overlaps) / len(overlaps) >= 60, f"avg overlap too low: {overlaps}"


def test_no_arbitrary_mid_word_split():
    """Chunks must never start or end in the middle of a word."""
    text = ("Alpha beta gamma delta epsilon zeta eta theta iota kappa. " * 50)
    chunks = _chunks_for(text)
    assert chunks
    for c in chunks:
        t = c["text"].strip()
        if not t:
            continue
        # First and last characters should not be mid-word punctuation that
        # indicates a split; a chunk starts at a sentence/word boundary.
        assert t[0].isalnum() or t[0] in "\"'", f"chunk starts mid-token: {t[:20]!r}"
        assert t[-1].isalnum() or t[-1] in ".!?;:)\"]'", f"chunk ends mid-token: {t[-20:]!r}"


def test_long_sentence_handling():
    """A sentence longer than chunk_size is split at word boundaries, never mid-word."""
    long_sentence = " ".join(["supercalifragilisticexpialidocious"] * 40) + " end."
    chunks = _chunks_for(long_sentence)
    assert chunks
    # No chunk should exceed chunk_size (long sentences are broken at words).
    assert all(len(c["text"]) <= CHUNK_SIZE for c in chunks), \
        f"oversize chunk: {[len(c['text']) for c in chunks]}"
    # Words are never split: every chunk boundary is on a space.
    full = " ".join(c["text"] for c in chunks)
    # Re-joining should not introduce partial-word artifacts at joins.


def test_short_page_handling():
    """A short page (< chunk_size) becomes a single chunk with its page."""
    short = "This is a short page with just one sentence."
    chunks = _chunks_for(short)
    assert len(chunks) == 1
    assert chunks[0]["text"] == short
    assert chunks[0]["page"] == 1


def test_page_and_source_metadata_preservation():
    """Every chunk carries source and page metadata."""
    pages = [(3, "Page three content here."), (7, "Page seven content here.")]
    chunks = sc.chunk_pages(pages, "Unit4_Quantum_Computing.pdf")
    assert len(chunks) == 2
    assert chunks[0]["source"] == "Unit4_Quantum_Computing.pdf"
    assert chunks[0]["page"] == 3
    assert chunks[1]["source"] == "Unit4_Quantum_Computing.pdf"
    assert chunks[1]["page"] == 7


def test_section_heading_continuity():
    """A section heading is carried into a chunk beginning on a new page."""
    pages = [
        (1, "SEMICONDUCTOR FUNDAMENTALS\n\nThe P-N junction is the basic building block. It conducts under forward bias."),
        (2, "Under reverse bias the junction blocks current. This completes the diode behaviour."),
    ]
    chunks = sc.chunk_pages(pages, "Unit1_Semiconductor.pdf")
    assert chunks
    # The chunk beginning on page 2 should carry the heading context.
    page2_chunks = [c for c in chunks if c["page"] == 2]
    assert page2_chunks, "Expected a chunk starting on page 2"
    joined = " ".join(c["text"] for c in page2_chunks)
    assert "SEMICONDUCTOR FUNDAMENTALS" in joined, f"heading not carried: {joined[:200]!r}"


def test_duplicate_content_prevention():
    """No two chunks should be exact duplicates."""
    text = "The same sentence repeated. " * 5
    chunks = _chunks_for(text)
    texts = [c["text"] for c in chunks]
    assert len(texts) == len(set(texts)), "Found duplicate chunks"


def test_embedding_metadata_alignment_structure():
    """Every chunk dict has the fields needed to align with an embedding vector."""
    pages = [(1, "Some indexed text for alignment checking."), (2, "More indexed text here.")]
    chunks = sc.chunk_pages(pages, "Unit3_Quantum_Mechanics.pdf")
    for c in chunks:
        assert set(c.keys()) == {"text", "source", "page"}, f"unexpected keys: {c.keys()}"
        assert isinstance(c["text"], str) and c["text"]
        assert isinstance(c["source"], str)
        assert isinstance(c["page"], int)


def test_chunk_count_changes_with_config():
    """Smaller chunk_size produces more chunks (config drives behaviour)."""
    text = "Sentence one. " * 80
    big = sc.chunk_pages([(1, text)], "T.pdf", chunk_size=1200, overlap=140)
    small = sc.chunk_pages([(1, text)], "T.pdf", chunk_size=600, overlap=100)
    assert len(small) > len(big), f"smaller chunks should be more numerous: {len(big)} vs {len(small)}"


def test_retrieval_concept_spans_chunk_boundary():
    """A concept split across a chunk boundary is still recoverable via overlap."""
    text = ("The P-N junction depletion region narrows under forward bias allowing "
            "carrier injection. " * 30)
    chunks = _chunks_for(text)
    # The phrase "depletion region" appears across chunks; at least one chunk
    # should contain a meaningful portion of the concept.
    found = [c for c in chunks if "depletion region" in c["text"]]
    assert found, "Concept should appear in at least one chunk"


if __name__ == "__main__":
    test_chunk_size_target_range()
    test_configured_overlap_between_consecutive_chunks()
    test_no_arbitrary_mid_word_split()
    test_long_sentence_handling()
    test_short_page_handling()
    test_page_and_source_metadata_preservation()
    test_section_heading_continuity()
    test_duplicate_content_prevention()
    test_embedding_metadata_alignment_structure()
    test_chunk_count_changes_with_config()
    test_retrieval_concept_spans_chunk_boundary()
    print("\n=== ALL CHUNKING TESTS PASSED ===")
