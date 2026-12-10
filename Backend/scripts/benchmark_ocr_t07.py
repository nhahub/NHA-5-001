"""
Empirical English OCR Candidate Comparison Benchmark (T07).

Compares available Python 3.13.5 OCR engines across isolated English golden
fixtures covering:
1. Standard multi-page scanned lecture PDFs (CER <= 5% target, latency, confidence)
2. Mixed native + scanned PDFs (selective page-level rasterization)
3. Two-column layout reading order (conservative midpoint column ordering)
4. Bordered 3-column table layout
5. Blank page zero-hallucination safety
6. Peak memory delta & RSS footprint, plus license and binary portability audit.

Usage:
    .venv\\Scripts\\python.exe Backend\\scripts\\benchmark_ocr_t07.py
"""

from __future__ import annotations

import json
import argparse
import hashlib
import socket
import platform
from unittest.mock import patch
from importlib.metadata import version
import os
import shutil
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pypdfium2 as pdfium
from pypdf import PdfReader
from rapidocr import RapidOCR

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Backend.tests.fixtures.v2_baseline_fixtures import (
    DOC_MIXED_NATIVE_PAGE,
    DOC_MIXED_SCANNED_PAGE,
    DOC_SCANNED_PAGES,
    DOC_TABLE_ROWS,
    DOC_TWO_COLUMN_LEFT,
    DOC_TWO_COLUMN_RIGHT,
    make_blank_scanned_pdf,
    make_mixed_pdf,
    make_scanned_pdf,
    make_table_scanned_pdf,
    make_two_column_scanned_pdf,
)


def levenshtein_distance(a: str, b: str) -> int:
    """Compute exact character-level Levenshtein edit distance."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, start=1):
        curr = [i]
        for j, ch_b in enumerate(b, start=1):
            cost = 0 if ch_a == ch_b else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate (edits / max(1, len(ref_norm))) on whitespace-normalized text."""
    ref = " ".join((reference or "").split())
    hyp = " ".join((hypothesis or "").split())
    if not ref:
        return 0.0 if not hyp else 1.0
    return levenshtein_distance(ref, hyp) / len(ref)


def _get_process_rss_mb(peak=False) -> float:
    """Return current Windows/POSIX process RSS in MB without third-party dependencies."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        proc = ctypes.windll.kernel32.GetCurrentProcess()
        fn = getattr(ctypes.windll.kernel32, "K32GetProcessMemoryInfo", None) or getattr(
            ctypes.windll.psapi, "GetProcessMemoryInfo", None
        )
        if fn:
            fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        if fn and fn(proc, ctypes.byref(counters), counters.cb):
            return round((counters.PeakWorkingSetSize if peak else counters.WorkingSetSize) / (1024 * 1024), 2)
    return 0.0


from AI_Modules.Extraction.ocr_layout import sort_ocr_lines_reading_order


def _render_pdf_pages_rgb(pdf_bytes: bytes, page_indices: Sequence[int], dpi: int) -> List[Tuple[np.ndarray, int]]:
    doc = pdfium.PdfDocument(pdf_bytes)
    rendered: List[Tuple[np.ndarray, int]] = []
    scale = dpi / 72.0
    try:
        for idx in page_indices:
            page = doc[idx]
            bitmap = page.render(scale=scale)
            try:
                pil_img = bitmap.to_pil().convert("RGB")
                rendered.append((np.array(pil_img), pil_img.width))
                pil_img.close()
            finally:
                bitmap.close()
                page.close()
    finally:
        doc.close()
    return rendered


def benchmark_rapidocr(dpi: int, fixtures: Dict[str, Any]) -> Dict[str, Any]:
    """Benchmark RapidOCR 3.10.0 + ONNXRuntime + pypdfium2 at `dpi`."""
    tracemalloc.start()
    rss_before = _get_process_rss_mb()
    t_init_0 = time.perf_counter()
    import rapidocr
    model_root = Path(rapidocr.__file__).parent / "models"
    model_files = {"Det": "PP-OCRv6_det_small.onnx", "Cls": "ch_ppocr_mobile_v2.0_cls_mobile.onnx", "Rec": "PP-OCRv6_rec_small.onnx"}
    params = {"Global.log_level": "error", "EngineConfig.onnxruntime.intra_op_num_threads": 4,
              "EngineConfig.onnxruntime.inter_op_num_threads": 1}
    model_manifest = []
    for role, filename in model_files.items():
        path = model_root / filename
        if not path.is_file():
            raise FileNotFoundError(f"Existing model required; automatic download forbidden: {filename}")
        params[f"{role}.model_path"] = str(path)
        model_manifest.append({"filename": filename, "bytes": path.stat().st_size,
                               "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    engine = RapidOCR(params=params)
    init_sec = round(time.perf_counter() - t_init_0, 3)

    per_page_latencies: List[float] = []
    confidences: List[float] = []

    # 1. Standard scanned pages (2 pages)
    scan_imgs = _render_pdf_pages_rgb(fixtures["scanned_pdf"], [0, 1], dpi=dpi)
    scan_cers: List[float] = []
    for ref_lines, (arr, w) in zip(DOC_SCANNED_PAGES, scan_imgs):
        t0 = time.perf_counter()
        out = engine(arr)
        per_page_latencies.append(time.perf_counter() - t0)
        ordered = sort_ocr_lines_reading_order(out.boxes, out.txts or (), out.scores or (), w)
        text = " ".join(t for t, _ in ordered)
        scan_cers.append(compute_cer(" ".join(ref_lines), text))
        confidences.extend(s for _, s in ordered)

    # 2. Mixed PDF (Page 1 native via pypdf, Page 2 OCR via pypdfium2)
    t_mix_0 = time.perf_counter()
    reader = PdfReader(fixtures["mixed_stream"])
    p1_native = (reader.pages[0].extract_text() or "").strip()
    p2_need_ocr = len((reader.pages[1].extract_text() or "").strip()) < 50
    mix_p2_cer = 1.0
    if p2_need_ocr:
        arr, w = _render_pdf_pages_rgb(fixtures["mixed_pdf"], [1], dpi=dpi)[0]
        t0 = time.perf_counter()
        out = engine(arr)
        per_page_latencies.append(time.perf_counter() - t0)
        ordered = sort_ocr_lines_reading_order(out.boxes, out.txts or (), out.scores or (), w)
        mix_p2_cer = compute_cer(" ".join(DOC_MIXED_SCANNED_PAGE), " ".join(t for t, _ in ordered))
        confidences.extend(s for _, s in ordered)
    mix_sec = round(time.perf_counter() - t_mix_0, 3)

    # 3. Two-column reading order
    col_arr, col_w = _render_pdf_pages_rgb(fixtures["two_col_pdf"], [0], dpi=dpi)[0]
    t0 = time.perf_counter()
    col_out = engine(col_arr)
    per_page_latencies.append(time.perf_counter() - t0)
    col_ordered = sort_ocr_lines_reading_order(col_out.boxes, col_out.txts or (), col_out.scores or (), col_w)
    col_text = " ".join(t for t, _ in col_ordered)
    col_expected = " ".join(list(DOC_TWO_COLUMN_LEFT) + list(DOC_TWO_COLUMN_RIGHT))
    col_cer = compute_cer(col_expected, col_text)
    left_pos = col_text.find("Column A")
    right_pos = col_text.find("Column B")
    split_pos = col_text.find("Prevent") if "Prevent" in col_text else col_text.find("split brain")
    two_col_order_ok = 0 <= left_pos < split_pos < right_pos

    # 4. Table layout
    tbl_arr, tbl_w = _render_pdf_pages_rgb(fixtures["table_pdf"], [0], dpi=dpi)[0]
    t0 = time.perf_counter()
    tbl_out = engine(tbl_arr)
    per_page_latencies.append(time.perf_counter() - t0)
    tbl_ordered = sort_ocr_lines_reading_order(tbl_out.boxes, tbl_out.txts or (), tbl_out.scores or (), tbl_w)
    tbl_text = " ".join(t for t, _ in tbl_ordered)
    tbl_expected = " ".join(cell for row in DOC_TABLE_ROWS for cell in row)
    tbl_cer = compute_cer(tbl_expected, tbl_text)

    # 5. Blank page zero-hallucination check
    blank_arr, _ = _render_pdf_pages_rgb(fixtures["blank_pdf"], [0], dpi=dpi)[0]
    t0 = time.perf_counter()
    blank_out = engine(blank_arr)
    per_page_latencies.append(time.perf_counter() - t0)
    blank_text = " ".join(blank_out.txts or ()).strip()

    _, peak_py_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after = _get_process_rss_mb()

    return {
        "candidate": f"RapidOCR 3.10.0 + ONNXRuntime 1.32.0 + pypdfium2 5.15.2 ({dpi} DPI)",
        "license": "RapidOCR/models Apache-2.0; ONNXRuntime MIT; pypdfium2 Apache-2.0/BSD-3-Clause plus PDFium third-party notices",
        "portable": True,
        "models": model_manifest,
        "cpu_threads": 4,
        "process_peak_working_set_mb": _get_process_rss_mb(peak=True),
        "scanned_page_cers": scan_cers,
        "init_seconds": init_sec,
        "scanned_cer": round(sum(scan_cers) / len(scan_cers), 4),
        "mixed_page1_native_chars": len(p1_native),
        "mixed_page2_ocr_cer": mix_p2_cer,
        "mixed_total_seconds": mix_sec,
        "two_column_cer": col_cer,
        "two_column_order_preserved": two_col_order_ok,
        "table_cer": tbl_cer,
        "blank_page_chars": len(blank_text),
        "mean_confidence": round(sum(confidences) / len(confidences), 4) if confidences else 0.0,
        "min_confidence": round(min(confidences), 4) if confidences else 0.0,
        "mean_latency_sec_per_page": round(sum(per_page_latencies) / len(per_page_latencies), 3),
        "max_latency_sec_per_page": round(max(per_page_latencies), 3),
        "python_peak_tracemalloc_mb": round(peak_py_bytes / (1024 * 1024), 2),
        "process_rss_delta_mb": round(max(0.0, rss_after - rss_before), 2),
        "process_rss_after_mb": rss_after,
    }


def benchmark_winrt_ocr(dpi: int, fixtures: Dict[str, Any]) -> Dict[str, Any]:
    """Benchmark built-in Windows.Media.Ocr (en-US) via PNG files + pypdfium2 5.15.2."""
    ps_executable = shutil.which("powershell")
    if os.name != "nt" or not ps_executable:
        return {"candidate": "Windows.Media.Ocr (WinRT)", "available": False}

    ps_script = r"""
param([string]$Folder)
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.IRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrResult, Windows.Foundation, ContentType=WindowsRuntime]
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Await($op, $type) {
    $m = $asTaskGeneric.MakeGenericMethod($type)
    $t = $m.Invoke($null, @($op))
    $t.Wait()
    return $t.Result
}
$lang = [Windows.Globalization.Language]::new('en-US')
$ErrorActionPreference = "Stop"
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
if ($null -eq $engine) { throw "English WinRT OCR language is unavailable" }
$results = @{}
foreach ($f in (Get-ChildItem -Path $Folder -Filter *.png | Sort-Object Name)) {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $sf = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($f.FullName)) ([Windows.Storage.StorageFile])
    $stream = Await ($sf.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
    $dec = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $rawBmp = Await ($dec.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
    $bmp = [Windows.Graphics.Imaging.SoftwareBitmap]::Convert($rawBmp, [Windows.Graphics.Imaging.BitmapPixelFormat]::Bgra8, [Windows.Graphics.Imaging.BitmapAlphaMode]::Premultiplied)
    $res = Await ($engine.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult])
    $sw.Stop()
    $lines = @()
    foreach ($line in $res.Lines) {
        $xmin = ($line.Words | ForEach-Object { $_.BoundingRect.X } | Measure-Object -Minimum).Minimum
        $ymin = ($line.Words | ForEach-Object { $_.BoundingRect.Y } | Measure-Object -Minimum).Minimum
        $xmax = ($line.Words | ForEach-Object { $_.BoundingRect.X + $_.BoundingRect.Width } | Measure-Object -Maximum).Maximum
        $ymax = ($line.Words | ForEach-Object { $_.BoundingRect.Y + $_.BoundingRect.Height } | Measure-Object -Maximum).Maximum
        $lines += @{ text = [string]$line.Text; box = @(@($xmin,$ymin),@($xmax,$ymin),@($xmax,$ymax),@($xmin,$ymax)) }
    }
    $results[$f.BaseName] = @{ text = [string]$res.Text; sec = [math]::Round($sw.Elapsed.TotalSeconds, 3); lines = $lines }

    $bmp.Dispose()
    $rawBmp.Dispose()
    $stream.Dispose()
}
$results["peak_working_set_mb"] = (Get-Process -Id $PID).PeakWorkingSet64 / 1MB
$results | ConvertTo-Json -Compress -Depth 10
"""
    (PROJECT_ROOT / "scratch").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="t07-winrt-", dir=PROJECT_ROOT / "scratch") as tmp:
        tmp_dir = Path(tmp)
        pages_map = {
            "scan1": _render_pdf_pages_rgb(fixtures["scanned_pdf"], [0], dpi=dpi)[0][0],
            "scan2": _render_pdf_pages_rgb(fixtures["scanned_pdf"], [1], dpi=dpi)[0][0],
            "mixed2": _render_pdf_pages_rgb(fixtures["mixed_pdf"], [1], dpi=dpi)[0][0],
            "twocol": _render_pdf_pages_rgb(fixtures["two_col_pdf"], [0], dpi=dpi)[0][0],
            "table": _render_pdf_pages_rgb(fixtures["table_pdf"], [0], dpi=dpi)[0][0],
            "blank": _render_pdf_pages_rgb(fixtures["blank_pdf"], [0], dpi=dpi)[0][0],
        }
        from PIL import Image
        for name, arr in pages_map.items():
            Image.fromarray(arr).save(tmp_dir / f"{name}.png")

        ps_file = tmp_dir / "run_winrt.ps1"
        ps_file.write_text(ps_script, encoding="utf-8")
        t0 = time.perf_counter()
        proc = subprocess.run(
            [ps_executable, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_file), "-Folder", str(tmp_dir)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        total_sec = round(time.perf_counter() - t0, 3)
        if proc.returncode != 0:
            return {"candidate": "Windows.Media.Ocr (WinRT)", "available": False, "error": proc.stderr[:240]}
        parsed = json.loads(proc.stdout.strip())
        for name, arr in pages_map.items():
            lines = parsed[name]["lines"]
            if isinstance(lines, dict):
                lines = [lines]
            ordered = sort_ocr_lines_reading_order([line["box"] for line in lines],
                [line["text"] for line in lines], [0.0] * len(lines), arr.shape[1])
            parsed[name]["text"] = " ".join(text for text, _ in ordered)

    scan_cers = [
        compute_cer(" ".join(DOC_SCANNED_PAGES[0]), parsed["scan1"].get("text") or ""),
        compute_cer(" ".join(DOC_SCANNED_PAGES[1]), parsed["scan2"].get("text") or ""),
    ]
    col_expected = " ".join(list(DOC_TWO_COLUMN_LEFT) + list(DOC_TWO_COLUMN_RIGHT))
    col_text = parsed["twocol"].get("text") or ""
    col_cer = compute_cer(col_expected, col_text)
    tbl_expected = " ".join(cell for row in DOC_TABLE_ROWS for cell in row)
    tbl_cer = compute_cer(tbl_expected, parsed["table"].get("text") or "")
    lats = [float(parsed[k]["sec"]) for k in ("scan1", "scan2", "mixed2", "twocol", "table")]

    return {
        "candidate": f"Windows.Media.Ocr (WinRT en-US) + pypdfium2 5.15.2 ({dpi} DPI)",
        "license": "Proprietary Windows Runtime OS API (Windows-only)",
        "portable": False,
        "process_peak_working_set_mb": round(parsed["peak_working_set_mb"], 2),
        "renderer_process_peak_working_set_mb": _get_process_rss_mb(peak=True),
        "memory_note": "WinRT peak is the PowerShell OCR process; renderer peak is separate, not a simultaneous combined peak",
        "scanned_page_cers": scan_cers,
        "max_latency_sec_per_page": round(max(lats), 3),
        "scanned_cer": round(sum(scan_cers) / len(scan_cers), 4),
        "mixed_page2_ocr_cer": compute_cer(" ".join(DOC_MIXED_SCANNED_PAGE), parsed["mixed2"].get("text") or ""),
        "two_column_cer": col_cer,
        "two_column_order_preserved": (
            0 <= col_text.find("Column A") < max(col_text.find("split brain"), col_text.find("prevent")) < col_text.find("Column B")
        ),
        "table_cer": tbl_cer,
        "blank_page_chars": len((parsed["blank"]["text"] or "").strip()),
        "confidence_scores_supported": False,
        "mean_latency_sec_per_page": round(sum(lats) / len(lats), 3),
        "subprocess_wall_seconds": total_sec,
    }


def make_fixtures() -> Dict[str, Any]:
    import io

    scanned_pdf = make_scanned_pdf(DOC_SCANNED_PAGES, dpi=150)
    mixed_pdf = make_mixed_pdf(DOC_MIXED_NATIVE_PAGE, DOC_MIXED_SCANNED_PAGE)
    two_col_pdf = make_two_column_scanned_pdf(DOC_TWO_COLUMN_LEFT, DOC_TWO_COLUMN_RIGHT, dpi=150)
    table_pdf = make_table_scanned_pdf(DOC_TABLE_ROWS, dpi=150)
    blank_pdf = make_blank_scanned_pdf(dpi=150)

    fixtures = {
        "scanned_pdf": scanned_pdf,
        "mixed_pdf": mixed_pdf,
        "mixed_stream": io.BytesIO(mixed_pdf),
        "two_col_pdf": two_col_pdf,
        "table_pdf": table_pdf,
        "blank_pdf": blank_pdf,
    }

    return fixtures


def select_candidate(results):
    eligible = [r for r in results if r.get("scanned_cer", 1) <= 0.05
                and max(r.get("scanned_page_cers", [1])) <= 0.05
                and r.get("mixed_page2_ocr_cer", 1) <= 0.05
                and r.get("two_column_order_preserved")
                and r.get("blank_page_chars", 1) == 0
                and r.get("max_latency_sec_per_page", 99) <= 15]
    # Prefer portable candidates that expose confidence for uncertain-page review.
    eligible.sort(key=lambda r: (not r.get("portable", False), r.get("scanned_cer", 1),
                                 r.get("table_cer", 1), r.get("mean_latency_sec_per_page", 99)))
    return eligible[0]["candidate"] if eligible else None


def run_ocr_comparison():
    results = []
    for candidate in ("rapid150", "rapid200", "winrt"):
        try:
            process = subprocess.run([sys.executable, __file__, "--candidate", candidate],
                                     capture_output=True, text=True, timeout=120)
            if process.returncode:
                results.append({"candidate": candidate, "available": False, "error": process.stderr[-1500:]})
            else:
                results.append(json.loads(process.stdout))
        except subprocess.TimeoutExpired:
            results.append({"candidate": candidate, "available": False, "error": "120-second candidate timeout"})
    return {"task": "T07", "language_scope": "printed English; synthetic fixtures only",
            "python": platform.python_version(), "platform": platform.platform(),
            "versions": {name: version(name) for name in ("rapidocr", "onnxruntime", "pypdfium2")},
            "method": "Separate candidate processes; identical 150-DPI source scans; shared box ordering; no network downloads",
            "selected_engine": select_candidate(results), "measured_results": results,
            "unmeasured_candidates": [
                {"candidate": "Tesseract/pytesseract", "reason": "Not installed; no accuracy claim"},
                {"candidate": "EasyOCR", "reason": "Not installed; no additional weights downloaded; no accuracy claim"},
                {"candidate": "PyMuPDF", "reason": "Not installed; OCR also needs Tesseract; AGPL/commercial licensing requires separate consideration"}]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", choices=("rapid150", "rapid200", "winrt"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    # Never fetch models/fonts implicitly: use installed local resources only.
    with patch.object(socket.socket, "connect", side_effect=RuntimeError("OCR benchmark is offline; downloads forbidden")):
        if args.candidate:
            fixtures = make_fixtures()
            result = benchmark_winrt_ocr(200, fixtures) if args.candidate == "winrt" else benchmark_rapidocr(int(args.candidate[-3:]), fixtures)
        else:
            result = run_ocr_comparison()
    serialized = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
