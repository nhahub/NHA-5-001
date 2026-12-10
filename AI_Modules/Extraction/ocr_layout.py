"""Conservative reading order shared by runtime OCR and its measured benchmark."""
from typing import Any, Sequence, List, Tuple

def sort_ocr_lines_reading_order(
    boxes: Any,
    txts: Sequence[str],
    scores: Sequence[float],
    page_width: int,
) -> List[Tuple[str, float]]:
    """
    Order OCR text boxes preserving multi-column layout before row sorting.

    Detects two side-by-side columns when horizontal spans sit cleanly on opposite
    sides of page_width / 2 without spanning across the center gutter.
    """
    if boxes is None or not txts:
        return []
    items = []
    for box, txt, score in zip(boxes, txts, scores):
        xs = [float(pt[0]) for pt in box]
        ys = [float(pt[1]) for pt in box]
        items.append((min(xs), max(xs), min(ys), sum(ys) / len(ys), str(txt), float(score)))

    mid_x = page_width / 2.0
    gutter = page_width * 0.03
    left_items = [it for it in items if it[1] <= mid_x + gutter]
    right_items = [it for it in items if it[0] >= mid_x - gutter and it not in left_items]
    spanning = [it for it in items if it not in left_items and it not in right_items]

    def _has_same_row_siblings(group: List[Any]) -> bool:
        y_bands = [round(it[3] / 18) for it in group]
        return len(y_bands) != len(set(y_bands))

    # Trigger column-first reading order only for genuine two-column prose (each side
    # has stacked lines, no 3+ column table rows sharing the same side & y band).
    if (
        len(left_items) >= 2
        and len(right_items) >= 2
        and len(spanning) == 0
        and not _has_same_row_siblings(left_items)
        and not _has_same_row_siblings(right_items)
    ):
        left_items.sort(key=lambda it: (round(it[3] / 18), it[0]))
        right_items.sort(key=lambda it: (round(it[3] / 18), it[0]))
        ordered = left_items + right_items
    else:
        items.sort(key=lambda it: (round(it[3] / 18), it[0]))
        ordered = items

    return [(it[4], it[5]) for it in ordered]


