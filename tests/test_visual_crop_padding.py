"""Regression tests for page-safe padding around Gemini visual boxes."""
import visual_index as vi


def test_expand_normalized_box_adds_margin_and_clamps_to_page():
    assert vi.expand_normalized_box([100, 100, 900, 900]) == [80, 88, 920, 912]
    assert vi.expand_normalized_box([0, 0, 990, 995]) == [0, 0, 1000, 1000]
