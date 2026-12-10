"""Expanded, layout-checked synthetic OCR measurement through the production subprocess runner."""
import json
from pathlib import Path
import time

from AI_Modules.Extraction.ocr_runner import OCRRunner, OCRFailure
from Backend.scripts.run_t23_journey import wrapped_reference_pages
from Backend.scripts.benchmark_ocr_t07 import compute_cer
from Backend.tests.fixtures.v2_baseline_fixtures import make_scanned_pdf


def main():
    root = Path(__file__).resolve().parents[2]
    pages = wrapped_reference_pages()
    data = make_scanned_pdf(pages)
    pdf_path = root / "tmp" / "pdfs" / "t23-wrapped-source.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.write_bytes(data)
    rows = []
    for index, lines in enumerate(pages):
        started = time.perf_counter()
        try:
            result = OCRRunner().recognize(data, index)
            rows.append({"page": index + 1, "cer": compute_cer(" ".join(lines), result["text"]),
                         "confidence": result["confidence"], "chars": len(result["text"]),
                         "seconds": round(time.perf_counter() - started, 3)})
        except OCRFailure as exc:
            rows.append({"page": index + 1, "error": str(exc), "cer": 1.0})
    report = {"date": "2026-12-04", "scope": "10 layout-checked synthetic scanned pages; includes sparse appendix",
              "pages": rows, "mean_page_cer": sum(row["cer"] for row in rows) / len(rows),
              "threshold": 0.05, "reference": "known rendered text; independent human quality review not performed"}
    path = root / "Documentation" / "T23_EXPANDED_OCR.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
