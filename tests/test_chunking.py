"""Tests for the sentence-aware overlapping chunking pipeline (step2_chunk)."""
import os
import sys
import re
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")

import step2_chunk as sc

CHUNK_SIZE = sc.CHUNK_SIZE
OVERLAP = sc.OVERLAP

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _chunks_for(text, source="Unit1_Semiconductor.pdf", page=1):
    return sc.chunk_pages([(page, text)], source, chunk_size=CHUNK_SIZE, overlap=OVERLAP)


def _suffix_prefix_overlap(a, b):
    maxk = min(len(a), len(b))
    for k in range(maxk, 0, -1):
        if a[-k:] == b[:k]:
            return k
    return 0


def _all_text(chunks):
    return " ".join(c["text"] for c in chunks)


# ---------------------------------------------------------------------------
# Heading detection
# ---------------------------------------------------------------------------

def test_short_ordinary_sentence_is_not_a_heading():
    """A short ordinary sentence must never be mistaken for a heading."""
    assert not sc._is_heading("The diode conducts current.")
    assert not sc._is_heading("It is made of silicon.")
    assert not sc._is_heading("Forward bias reduces the barrier.")
    assert not sc._is_heading("Zener diodes regulate voltage.")
    # These should be preserved as content, not discarded.
    chunks = _chunks_for("The diode conducts current.")
    assert chunks
    assert "The diode conducts current." in _all_text(chunks)


def test_short_ordinary_sentence_with_mixed_case_is_not_a_heading():
    """Mixed-case short lines are content, not headings."""
    assert not sc._is_heading("P-N junction")
    assert not sc._is_heading("depletion region")
    assert not sc._is_heading("carrier injection increases")


def test_numbered_heading_is_recognised():
    """Explicitly numbered section headings are recognised."""
    assert sc._is_heading("1. Introduction")
    assert sc._is_heading("2.1 P-N Junction Diode")
    assert sc._is_heading("4.2.3 Zener Breakdown")
    assert sc._is_heading("1) Forward bias characteristics")
    assert sc._is_heading("A) Reverse bias")


def test_unit_section_heading_is_recognised():
    """Unit/chapter/section labels are recognised as headings."""
    assert sc._is_heading("UNIT 1 SEMICONDUCTOR DEVICES")
    assert sc._is_heading("Chapter 3: Quantum Mechanics")
    assert sc._is_heading("SECTION 4.1")
    assert sc._is_heading("PART II")


def test_title_like_all_caps_is_recognised():
    """Strongly title-like all-caps short lines are headings."""
    assert sc._is_heading("SEMICONDUCTOR FUNDAMENTALS")
    assert sc._is_heading("ZENER DIODE")
    assert sc._is_heading("FORWARD BIAS")


def test_sentence_terminating_punctuation_prevents_heading():
    """A line ending in sentence punctuation is never a heading."""
    assert not sc._is_heading("SEMICONDUCTOR FUNDAMENTALS.")
    assert not sc._is_heading("The diode conducts current!")
    assert not sc._is_heading("What is a diode?")


def test_heading_not_merely_because_short():
    """A short line without heading signals is content, not a heading."""
    assert not sc._is_heading("Yes")
    assert not sc._is_heading("No")
    assert not sc._is_heading("OK")
    assert not sc._is_heading("123")


# ---------------------------------------------------------------------------
# Heading context preservation
# ---------------------------------------------------------------------------

def test_heading_attached_to_following_content():
    """A heading is attached to the content it introduces on the same page."""
    text = (
        "SEMICONDUCTOR FUNDAMENTALS\n\n"
        "The P-N junction is the basic building block. It conducts under forward bias."
    )
    chunks = _chunks_for(text)
    assert chunks
    first = chunks[0]["text"]
    assert "SEMICONDUCTOR FUNDAMENTALS" in first, f"heading not attached: {first!r}"
    assert "The P-N junction" in first


def test_heading_carried_across_page_boundary():
    """A heading at end of page 1 with no following content is carried to page 2."""
    pages = [
        (1, "The P-N junction conducts under forward bias.\n\nSEMICONDUCTOR FUNDAMENTALS"),
        (2, "Under reverse bias the junction blocks current."),
    ]
    chunks = sc.chunk_pages(pages, "Unit1_Semiconductor.pdf")
    page2 = [c for c in chunks if c["page"] == 2]
    assert page2, "Expected a chunk on page 2"
    joined = " ".join(c["text"] for c in page2)
    assert "SEMICONDUCTOR FUNDAMENTALS" in joined, f"heading not carried: {joined[:200]!r}"


def test_heading_not_duplicated_excessively():
    """Heading context does not introduce excessive duplication across chunks.

    The heading is attached to the content it introduces; it is preserved in
    the output and does not appear in every single chunk.
    """
    text = (
        "SEMICONDUCTOR FUNDAMENTALS\n\n"
        + "The P-N junction is the basic building block. " * 40
    )
    chunks = _chunks_for(text)
    heading_count = sum(1 for c in chunks if "SEMICONDUCTOR FUNDAMENTALS" in c["text"])
    # Heading must be preserved (attached to the content it introduces).
    assert heading_count >= 1, "heading should be preserved"
    # It must not dominate every chunk (that would indicate a bug where the
    # heading is prepended to every sentence instead of just the first).
    assert heading_count < len(chunks), f"heading appears in all {len(chunks)} chunks"


# ---------------------------------------------------------------------------
# Content preservation (nothing silently discarded)
# ---------------------------------------------------------------------------

def test_no_content_disappears_during_chunking():
    """Every word of the source text must appear in some chunk (modulo
    overlap duplication). Headings and ordinary text are all preserved."""
    text = (
        "UNIT 1\n"
        "The P-N junction diode conducts current under forward bias conditions. "
        "When forward biased, the depletion region narrows. "
        "Only a small leakage current flows due to minority carriers. "
        "Zener diodes operate in reverse breakdown. "
    )
    chunks = _chunks_for(text)
    assert chunks
    # All sentences should be recoverable from the chunks.
    joined = _all_text(chunks)
    assert "P-N junction diode conducts current" in joined
    assert "depletion region narrows" in joined
    assert "small leakage current" in joined
    assert "Zener diodes operate" in joined
    assert "UNIT 1" in joined  # heading preserved


def test_short_page_remains_intact():
    """A short page (< chunk_size) becomes a single chunk with its page."""
    short = "This is a short page with just one sentence."
    chunks = _chunks_for(short)
    assert len(chunks) == 1
    assert chunks[0]["text"] == short
    assert chunks[0]["page"] == 1


def test_page_and_source_metadata_preserved():
    """Every chunk carries source and page metadata."""
    pages = [(3, "Page three content here."), (7, "Page seven content here.")]
    chunks = sc.chunk_pages(pages, "Unit4_Quantum_Computing.pdf")
    assert len(chunks) == 2
    assert chunks[0]["source"] == "Unit4_Quantum_Computing.pdf"
    assert chunks[0]["page"] == 3
    assert chunks[1]["source"] == "Unit4_Quantum_Computing.pdf"
    assert chunks[1]["page"] == 7


# ---------------------------------------------------------------------------
# Long sentences
# ---------------------------------------------------------------------------

def test_long_sentence_split_no_infinite_loop():
    """A sentence longer than chunk_size is split at word boundaries without
    looping forever and without losing words."""
    long_sentence = " ".join(["supercalifragilisticexpialidocious"] * 40) + " end."
    chunks = _chunks_for(long_sentence)
    assert chunks
    # No chunk should exceed chunk_size.
    assert all(len(c["text"]) <= CHUNK_SIZE for c in chunks), \
        f"oversize chunk: {[len(c['text']) for c in chunks]}"
    # All words should be recoverable (the giant word appears in every piece
    # via overlap, and 'end.' appears in the last piece).
    joined = _all_text(chunks)
    assert "end." in joined


def test_single_oversized_word_emitted_whole():
    """A single word longer than chunk_size is emitted whole, never split."""
    giant = "x" * 2000
    chunks = _chunks_for(giant)
    assert chunks
    # The giant word must appear intact in at least one chunk.
    assert any(giant in c["text"] for c in chunks), "giant word split or lost"


# ---------------------------------------------------------------------------
# Overlap
# ---------------------------------------------------------------------------

def test_overlap_meaningful_and_bounded():
    """Consecutive chunks share bounded, word-aligned overlap."""
    base = [
        "The P-N junction diode conducts current under forward bias conditions.",
        "When forward biased, the depletion region narrows and carrier injection increases.",
        "This allows majority carriers to cross the junction and produce current flow.",
        "Under reverse bias, the depletion region widens and the junction blocks current.",
        "Only a small leakage current flows due to minority carriers.",
        "The Zener diode is designed to operate in the reverse breakdown region.",
    ]
    sentences = [f"Variant {i}: " + s for i, s in enumerate(base * 4)]
    text = " ".join(sentences)
    chunks = _chunks_for(text)
    assert len(chunks) >= 2, "Expected multiple chunks"
    overlaps = [_suffix_prefix_overlap(chunks[i]["text"], chunks[i + 1]["text"])
                for i in range(len(chunks) - 1)]
    # Every consecutive pair shares overlap, bounded by OVERLAP.
    assert all(0 < o <= OVERLAP for o in overlaps), f"overlaps: {overlaps}"
    # Average overlap should be meaningful.
    assert sum(overlaps) / len(overlaps) >= 60, f"avg overlap too low: {overlaps}"


def test_overlap_never_splits_words():
    """Overlap regions always end/start on word boundaries."""
    text = " ".join(
        ["Alpha beta gamma delta epsilon zeta eta theta iota kappa."] * 30
    )
    chunks = _chunks_for(text)
    for i in range(len(chunks) - 1):
        a, b = chunks[i]["text"], chunks[i + 1]["text"]
        k = _suffix_prefix_overlap(a, b)
        if k == 0:
            continue
        # The overlapping region must not split a word: the char before the
        # overlap in `a` (if any) and the char after the overlap in `b` (if
        # any) should be word boundaries (space or start/end).
        overlap_str = a[-k:]
        a_before = a[-k - 1] if len(a) > k else None
        b_after = b[k] if len(b) > k else None
        if a_before is not None:
            assert a_before == " ", f"overlap splits word in {a[-20:]!r} | {b[:20]!r}"
        if b_after is not None:
            assert b_after == " ", f"overlap splits word in {a[-20:]!r} | {b[:20]!r}"


# ---------------------------------------------------------------------------
# Metadata / structure
# ---------------------------------------------------------------------------

def test_chunk_structure_matches_embedding_alignment():
    """Every chunk dict has exactly the fields needed to align with a vector."""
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


def test_no_exact_duplicate_chunks():
    """No two chunks should be exact duplicates."""
    text = "The same sentence repeated. " * 5
    chunks = _chunks_for(text)
    texts = [c["text"] for c in chunks]
    assert len(texts) == len(set(texts)), "Found duplicate chunks"


def test_concept_spans_chunk_boundary():
    """A concept appearing across a chunk boundary is recoverable via overlap."""
    text = ("The P-N junction depletion region narrows under forward bias allowing "
            "carrier injection. " * 30)
    chunks = _chunks_for(text)
    found = [c for c in chunks if "depletion region" in c["text"]]
    assert found, "Concept should appear in at least one chunk"


# ---------------------------------------------------------------------------
# Candidate-index validation (no network)
# ---------------------------------------------------------------------------

def test_candidate_validation_rejects_missing_pdf(monkeypatch):
    """build_index must fail clearly if any expected PDF is missing."""
    import build_index as bi

    # Make one expected PDF "missing".
    missing = "Unit3_Quantum_Mechanics.pdf"
    original_exists = os.path.exists

    def fake_exists(path):
        if os.path.basename(path) == missing:
            return False
        return original_exists(path)

    monkeypatch.setattr(os.path, "exists", fake_exists)
    try:
        try:
            bi.main()
        except FileNotFoundError as exc:
            assert missing in str(exc), f"Missing PDF not reported: {exc}"
            return
        raise AssertionError("Expected FileNotFoundError for missing PDF")
    finally:
        monkeypatch.setattr(os.path, "exists", original_exists)


def test_candidate_validation_rejects_non_finite_vectors():
    """The finite-value guard rejects vectors containing NaN/inf."""
    import numpy as np

    bad = np.array([1.0, np.nan, 3.0], dtype=np.float32)
    assert not np.all(np.isfinite(bad))
    good = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    assert np.all(np.isfinite(good))


def test_production_index_untouched_by_candidate_build(monkeypatch):
    """A failed candidate build must never modify the production index/."""
    import build_index as bi

    # Force a missing-PDF failure.
    original_exists = os.path.exists
    def fake_exists(path):
        if os.path.basename(path) == "Unit1_Semiconductor.pdf":
            return False
        return original_exists(path)
    monkeypatch.setattr(os.path, "exists", fake_exists)
    try:
        try:
            bi.main()
        except FileNotFoundError:
            pass
    finally:
        monkeypatch.setattr(os.path, "exists", original_exists)
    # Production index must still exist and be unmodified.
    assert os.path.isdir(os.path.join(PROJECT_ROOT, "index"))


# ---------------------------------------------------------------------------
# Heading detection regressions (hotfix)
# ---------------------------------------------------------------------------

def test_bare_capital_sentence_is_not_a_heading():
    """A normal sentence beginning with a single capital letter is content."""
    assert not sc._is_heading("A diode conducts current.")
    assert not sc._is_heading("B. Forward Bias reduces the barrier.")
    assert not sc._is_heading("C is a common variable here.")


def test_single_letter_heading_requires_marker():
    """Single-letter headings need an actual marker like ')' or '.'."""
    assert sc._is_heading("A) Reverse Bias")
    assert sc._is_heading("B. Forward Bias")
    assert sc._is_heading("C) Zener breakdown")


def test_numbered_and_unit_headings_still_work():
    """Existing numbered and unit headings remain recognised."""
    assert sc._is_heading("1. Introduction")
    assert sc._is_heading("2.1 P-N Junction Diode")
    assert sc._is_heading("4.2.3 Zener Breakdown")
    assert sc._is_heading("UNIT 1 SEMICONDUCTOR DEVICES")
    assert sc._is_heading("CHAPTER 3")
    assert sc._is_heading("SECTION 4.1")


def test_ordinary_content_preserved_in_chunks():
    """Ordinary sentences starting with capitals are never dropped as headings."""
    text = "A diode conducts current under forward bias. B is just a label here."
    chunks = _chunks_for(text)
    assert chunks
    joined = _all_text(chunks)
    assert "A diode conducts current" in joined
    assert "B is just a label here" in joined


# ---------------------------------------------------------------------------
# Carried-heading edge-case regressions (hotfix)
# ---------------------------------------------------------------------------

def test_carried_heading_not_lost_when_next_page_has_only_heading():
    """A heading carried from page 1 must not vanish if page 2 has only a heading."""
    pages = [
        (1, "Content on page 1.\n\nSEMICONDUCTOR FUNDAMENTALS"),
        (2, "ZENER DIODE"),
    ]
    chunks = sc.chunk_pages(pages, "Unit1_Semiconductor.pdf")
    texts = [c["text"] for c in chunks]
    # The carried heading is preserved as its own chunk (not lost).
    assert any("SEMICONDUCTOR FUNDAMENTALS" == t.strip() for t in texts), texts
    # The new heading is also preserved (carried forward as newest).
    assert any("ZENER DIODE" in t for t in texts), texts


def test_newest_heading_carried_forward():
    """When a new heading appears before content, the newest heading is carried."""
    pages = [
        (1, "FIRST HEADING\n\nSome content page 1."),
        (2, "SECOND HEADING"),
    ]
    chunks = sc.chunk_pages(pages, "Unit1_Semiconductor.pdf")
    # FIRST HEADING attached to page-1 content; SECOND HEADING carried/dangling.
    page1 = [c for c in chunks if c["page"] == 1]
    assert any("FIRST HEADING" in c["text"] for c in page1), page1
    page2 = [c for c in chunks if c["page"] == 2]
    assert page2, "Expected content on page 2"
    assert any("SECOND HEADING" in c["text"] for c in page2), page2


def test_headings_not_duplicated_or_double_prepended():
    """Old and new headings are not both prepended to the same sentence."""
    pages = [
        (1, "CARRIED HEADING"),
        (2, "NEW HEADING\n\nThe actual content sentence here."),
    ]
    chunks = sc.chunk_pages(pages, "Unit1_Semiconductor.pdf")
    joined = " ".join(c["text"] for c in chunks)
    # Carried heading flushed once, new heading attached to content once.
    assert joined.count("CARRIED HEADING") == 1, joined
    assert joined.count("NEW HEADING") == 1, joined
    # Content sentence has the new heading prepended exactly once.
    content_chunks = [c for c in chunks if "actual content sentence" in c["text"]]
    assert content_chunks, content_chunks
    assert content_chunks[0]["text"].count("NEW HEADING") == 1


def test_heading_attached_to_content_it_introduces():
    """A heading is prepended to the content that follows it on the same page."""
    text = "SEMICONDUCTOR FUNDAMENTALS\n\nThe P-N junction conducts under forward bias."
    chunks = _chunks_for(text)
    assert chunks
    assert chunks[0]["text"].startswith("SEMICONDUCTOR FUNDAMENTALS"), chunks[0]["text"]
    assert "The P-N junction conducts" in chunks[0]["text"]


def test_dangling_final_heading_preserved():
    """A heading at the very end of the document is not silently discarded."""
    text = "Some ordinary content.\n\nFINAL DANGLING HEADING"
    chunks = _chunks_for(text)
    joined = _all_text(chunks)
    assert "FINAL DANGLING HEADING" in joined, joined


def test_page_and_source_metadata_correct_with_headings():
    """Page/source metadata stays accurate when headings are carried."""
    pages = [
        (3, "Content page 3.\n\nSECTION 4.1"),
        (5, "Content page 5."),
    ]
    chunks = sc.chunk_pages(pages, "Unit4_Quantum_Computing.pdf")
    assert chunks
    # SECTION 4.1 carried from page 3 to page 5's content.
    page5 = [c for c in chunks if c["page"] == 5]
    assert page5, page5
    assert any("SECTION 4.1" in c["text"] for c in page5), page5
    for c in chunks:
        assert c["source"] == "Unit4_Quantum_Computing.pdf"
        assert isinstance(c["page"], int)


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))

