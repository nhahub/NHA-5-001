"""Hard timeout and process isolation for native OCR libraries."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

_slots = threading.BoundedSemaphore(2)


class OCRFailure(Exception):
    pass


class OCRRunner:
    def __init__(self, timeout_seconds=15):
        if not 0 < timeout_seconds <= 15:
            raise ValueError("OCR timeout must be within 0-15 seconds")
        self.timeout_seconds = timeout_seconds

    def recognize(self, pdf_bytes, page_index):
        with _slots, tempfile.TemporaryDirectory(prefix="eduvance-ocr-") as directory:
            path = Path(directory) / "source.pdf"
            path.write_bytes(pdf_bytes)
            try:
                process = subprocess.run([sys.executable, "-m", "AI_Modules.Extraction.ocr_worker",
                    str(path), str(page_index)], cwd=Path(__file__).resolve().parents[2],
                    capture_output=True, text=True, encoding="utf-8", timeout=self.timeout_seconds,
                    creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
            except subprocess.TimeoutExpired as exc:
                # subprocess.run kills and waits for the child before raising.
                raise OCRFailure("ocr_timeout") from exc
            except OSError as exc:
                raise OCRFailure("ocr_process_unavailable") from exc
            try:
                result = json.loads(process.stdout)
            except (ValueError, TypeError) as exc:
                raise OCRFailure("ocr_invalid_output") from exc
            if not isinstance(result, dict):
                raise OCRFailure("ocr_invalid_output")
            if process.returncode or "error" in result:
                raise OCRFailure(result.get("reason", "ocr_failed"))
            if not isinstance(result.get("text"), str) or not all(key in result for key in ("engine", "version", "blank")):
                raise OCRFailure("ocr_invalid_output")
            score = result.get("confidence")
            if score is not None and (not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1):
                raise OCRFailure("ocr_invalid_output")
            return result
