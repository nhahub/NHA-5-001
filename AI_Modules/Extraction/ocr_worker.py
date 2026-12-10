"""One bounded OCR page per child process. Never download models or call a cloud API."""
import json
from pathlib import Path
import socket
import sys
from unittest.mock import patch


def recognize(path, page_index):
    import numpy as np
    import pypdfium2 as pdfium
    from importlib.metadata import version
    from .ocr_layout import sort_ocr_lines_reading_order

    document = pdfium.PdfDocument(path)
    try:
        page = document[page_index]
        try:
            width, height = page.get_size()
            if max(width, height) * 200 / 72 > 4000 or width * height * (200 / 72) ** 2 > 16_000_000:
                raise ValueError("page_dimensions_exceed_render_budget")
            bitmap = page.render(scale=200 / 72)
            try:
                image = bitmap.to_pil().convert("RGB")
                pixels = np.array(image)
                image.close()
            finally:
                bitmap.close()
        finally:
            page.close()
    finally:
        document.close()
    if int(pixels.min()) >= 250 and int(pixels.min()) == int(pixels.max()):
        return {"text": "", "blank": True, "confidence": None, "boxes": [],
                "engine": "pdfium_blank_check", "version": version("pypdfium2")}

    import rapidocr
    from rapidocr import RapidOCR
    model_root = Path(rapidocr.__file__).parent / "models"
    files = {"Det": "PP-OCRv6_det_small.onnx", "Cls": "ch_ppocr_mobile_v2.0_cls_mobile.onnx",
             "Rec": "PP-OCRv6_rec_small.onnx"}
    params = {"Global.log_level": "error", "EngineConfig.onnxruntime.intra_op_num_threads": 4,
              "EngineConfig.onnxruntime.inter_op_num_threads": 1, "EngineConfig.onnxruntime.use_cuda": False}
    for role, filename in files.items():
        model_path = model_root / filename
        if not model_path.is_file():
            raise FileNotFoundError("ocr_model_missing")
        params[f"{role}.model_path"] = str(model_path)
    engine = RapidOCR(params=params)
    result = engine(pixels)
    attempts = 1
    def quality(output):
        pairs = list(zip(output.txts or (), output.scores or ()))
        meaningful = [float(score) for text, score in pairs if sum(c.isalnum() for c in text) >= 3]
        return min(meaningful or [float(score) for _, score in pairs], default=0.0)

    def average_quality(output):
        pairs = list(zip(output.txts or (), output.scores or ()))
        count = sum(len(text) for text, _ in pairs)
        return sum(len(text) * float(score) for text, score in pairs) / max(1, count)

    # Recover sparse text at its original resolution, without the surrounding
    # blank page dominating detection. Keep boxes in original page coordinates.
    region, offset = pixels, (0, 0)
    if not result.txts:
        ink = np.min(pixels, axis=2) < 200
        ys, xs = np.where(ink)
        if len(xs) >= 20:
            x0, y0 = max(0, int(xs.min()) - 40), max(0, int(ys.min()) - 40)
            x1, y1 = min(pixels.shape[1], int(xs.max()) + 41), min(pixels.shape[0], int(ys.max()) + 41)
            if (x1 - x0) * (y1 - y0) < pixels.shape[0] * pixels.shape[1] // 2:
                region, offset = pixels[y0:y1, x0:x1], (x0, y0)
                result = engine(region)
                attempts += 1
    # The orientation classifier can rotate upright lines. Retain its result
    # for rotated scans unless recognition without it improves confidence and
    # preserves the number of recognized regions.
    if quality(result) < 0.9:
        alternative = engine(region, use_cls=False)
        attempts += 1
        if (len(alternative.txts or ()) >= len(result.txts or ())
                and quality(alternative) > quality(result)):
            result = alternative
    rotated = False
    if attempts < 3 and average_quality(result) < 0.85:
        alternative = engine(np.ascontiguousarray(np.rot90(region, 2)), use_cls=False)
        attempts += 1
        if (len(alternative.txts or ()) >= len(result.txts or ())
                and quality(alternative) > quality(result)):
            result, rotated = alternative, True
    texts, scores = result.txts or (), result.scores or ()
    ordered = sort_ocr_lines_reading_order(result.boxes, texts, scores, region.shape[1])
    if rotated and result.boxes is not None:
        result.boxes = np.asarray([region.shape[1] - 1, region.shape[0] - 1]) - np.asarray(result.boxes)
    if result.boxes is not None and offset != (0, 0):
        result.boxes = np.asarray(result.boxes) + np.asarray(offset)
    # A low-confidence isolated diagram mark must not block an otherwise
    # readable lecture. Preserve every box and its original confidence.
    substantive_scores = [float(score) for text, score in ordered if sum(c.isalnum() for c in text) >= 3]
    ignored_marks = sum(float(score) < 0.65 and sum(c.isalnum() for c in text) < 3 for text, score in ordered)
    return {"text": "\n".join(text for text, _ in ordered), "blank": False,
            "confidence": min(substantive_scores or [float(score) for _, score in ordered], default=0.0),
            "low_confidence_marks": ignored_marks,
            "boxes": [{"points": np.asarray(box).tolist(), "text": text, "confidence": float(score)}
                      for box, text, score in zip(result.boxes if result.boxes is not None else [], texts, scores)],
            "engine": "rapidocr", "version": version("rapidocr"), "dpi": 200, "attempts": attempts}


if __name__ == "__main__":
    try:
        with patch.object(socket.socket, "connect", side_effect=RuntimeError("network_forbidden")):
            output = recognize(sys.argv[1], int(sys.argv[2]))
        print(json.dumps(output))
    except Exception as exc:
        # No paths or document contents in diagnostics crossing the process boundary.
        print(json.dumps({"error": type(exc).__name__, "reason": str(exc) if str(exc) in
            ("ocr_model_missing", "page_dimensions_exceed_render_budget", "network_forbidden") else "ocr_failed"}))
        sys.exit(1)
