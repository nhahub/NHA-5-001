"""Check OCR scoring/selection without invoking OCR or downloading models."""
import pytest

pytest.importorskip("rapidocr", reason="Optional T07 benchmark dependencies are not installed")
pytest.importorskip("pypdfium2")
from Backend.scripts.benchmark_ocr_t07 import compute_cer, select_candidate, sort_ocr_lines_reading_order


def test_cer_counts_edits_and_whitespace_without_hiding_errors():
    assert compute_cer("a b", "a\n b") == 0
    assert compute_cer("", "") == 0
    assert compute_cer("", "invented") == 1
    assert compute_cer("abc", "adc") == pytest.approx(1 / 3)
    assert compute_cer("abc", "ab") == pytest.approx(1 / 3)


def box(x, y, width=100):
    return [[x, y], [x + width, y], [x + width, y + 10], [x, y + 10]]


def test_column_order_and_table_row_order():
    result = sort_ocr_lines_reading_order([box(600, 10), box(10, 40), box(10, 10), box(600, 40)],
        ["R1", "L2", "L1", "R2"], [1] * 4, 1000)
    assert [text for text, _ in result] == ["L1", "L2", "R1", "R2"]
    boxes = [box(x, y, 50) for y in (10, 40) for x in (10, 300, 700)]
    assert [text for text, _ in sort_ocr_lines_reading_order(boxes, list("abcdef"), [1] * 6, 1000)] == list("abcdef")


def test_central_boxes_are_never_duplicated():
    boxes = [box(10, 10), box(10, 40), box(490, 70, 20), box(700, 10), box(700, 40)]
    result = sort_ocr_lines_reading_order(boxes, list("abcde"), [1] * 5, 1000)
    assert sorted(text for text, _ in result) == list("abcde")


def test_selection_fails_closed_for_bad_quality_or_unavailable_candidates():
    assert select_candidate([{"candidate": "missing", "available": False}]) is None
    valid = dict(candidate="measured", scanned_cer=0.01, scanned_page_cers=[0.01, 0],
        mixed_page2_ocr_cer=0.01, two_column_order_preserved=True, blank_page_chars=0,
        max_latency_sec_per_page=2, portable=True)
    assert select_candidate([valid]) == "measured"
    assert select_candidate([{**valid, "candidate": "OS-only", "portable": False}, valid]) == "measured"
    for failure in ({"scanned_page_cers": [0.08, 0]}, {"mixed_page2_ocr_cer": 0.1},
                    {"two_column_order_preserved": False}, {"blank_page_chars": 1},
                    {"max_latency_sec_per_page": 16}):
        assert select_candidate([{**valid, **failure}]) is None
