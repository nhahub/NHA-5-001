"""Selective Vision LLM verification for complex or low-confidence PDF pages (Step 3A)."""
from __future__ import annotations

import io
import logging
import re
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

_MATH_SYMBOLS_RE = re.compile(r"[∑∏∫∂∇√≈≠≤≥∈∉∀∃±×÷∞α-ωΑ-Ω]")
_BROKEN_EQUATION_RE = re.compile(r"(?:\n[=+\-*/^]\n|\b(?:equation|theorem|lemma|corollary|proof|matrix|integral|derivative)\b)", re.IGNORECASE)
_CODE_CUE_RE = re.compile(
    r"(?:^\s*(?:def |class |async def |return |import |from .+ import |function |public |private |#include\b|SELECT\b|CREATE TABLE\b)|[{};]|=>|->)",
    re.MULTILINE,
)
_DIAGRAM_TABLE_RE = re.compile(
    r"\b(?:fig\.?|figure|diagram|flowchart|block diagram|architecture diagram|chart|graph|plot|table\s+\d+)\b",
    re.IGNORECASE,
)

VISION_OCR_SYSTEM_PROMPT = (
    "You are a precision English Academic Document OCR & Diagram Verifier. "
    "Transcribe all legible English educational content from this page accurately. "
    "Format mathematical equations using LaTeX ($...$ inline, $$...$$ block). "
    "Format programming code using language-tagged fenced Markdown code blocks (e.g. ```python). "
    "Format tables as clean Markdown tables. "
    "For figures or diagrams, concisely describe structural relationships and text labels without inventing facts. "
    "Ignore repeated administrative headers/footers, slide dates, and page numbers. "
    "Keep English only: if the page is blank reply [BLANK]; if predominantly non-English reply [UNSUPPORTED_LANGUAGE]."
)


def classify_vision_need(
    native_text: str,
    ocr_text: str,
    *,
    has_images: bool,
    confidence: Optional[float],
    needs_review: bool,
    flags: Dict[str, Any],
) -> Optional[str]:
    """Return a concise trigger reason only when visual verification adds value; None for ordinary text pages."""
    combined = (ocr_text or native_text or "").strip()

    if (
        needs_review
        or flags.get("low_ocr_confidence")
        or flags.get("empty_ocr")
        or flags.get("non_text_or_unreadable_visual_content")
        or flags.get("native_extraction_failed")
        or "\ufffd" in native_text
        or (ocr_text and confidence is not None and confidence < 0.85)
    ):
        return "low_confidence_ocr"

    has_ocr_source = bool(ocr_text)
    if (flags.get("mathematical_notation") and (has_images or has_ocr_source)) or (
        (_MATH_SYMBOLS_RE.search(combined) or _BROKEN_EQUATION_RE.search(combined))
        and (has_images or has_ocr_source)
    ):
        return "math_equations"

    if _CODE_CUE_RE.search(combined) and (
        has_images
        or has_ocr_source
        or "\ufffd" in native_text
    ):
        return "programming_code"

    if has_images and (
        _DIAGRAM_TABLE_RE.search(combined)
        or flags.get("low_confidence_visual_marks")
        or len(combined) < 120
    ):
        return "table_or_diagram"

    return None


def render_pdf_page_png(pdf_bytes: bytes, page_index: int) -> bytes:
    """Render a single PDF page to PNG bytes within strict dimension & pixel budgets."""
    import pypdfium2 as pdfium

    with io.BytesIO(pdf_bytes) as buf:
        document = pdfium.PdfDocument(buf.getvalue())
        try:
            page = document[page_index]
            try:
                width, height = page.get_size()
                scale = 200 / 72
                if max(width, height) * scale > 4000 or width * height * (scale ** 2) > 16_000_000:
                    raise ValueError("page_dimensions_exceed_render_budget")
                bitmap = page.render(scale=scale)
                try:
                    image = bitmap.to_pil().convert("RGB")
                    out = io.BytesIO()
                    image.save(out, format="PNG")
                    image.close()
                    return out.getvalue()
                finally:
                    bitmap.close()
            finally:
                page.close()
        finally:
            document.close()


def verify_page_with_vision(
    gateway: Any,
    pdf_bytes: bytes,
    page_index: int,
    *,
    reason: str,
    existing_text: str,
) -> Optional[Dict[str, Any]]:
    """Run selective Vision LLM verification on a page and return normalized result or None on error."""
    if gateway is None or not gateway.is_enabled("vision_ocr"):
        return None
    try:
        png_bytes = render_pdf_page_png(pdf_bytes, page_index)
        user_prompt = (
            f"Verification trigger: {reason} (PDF Page {page_index + 1}).\n"
            "Existing raw text extract for cross-reference (may omit equations, tables, code, or scanned text):\n"
            f"{(existing_text or '(none)')[:3000]}"
        )
        resp = gateway.generate_vision_text(
            system_prompt=VISION_OCR_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            image_bytes=png_bytes,
            mime_type="image/png",
            profile="vision_ocr",
            temperature=0.1,
            max_tokens=3072,
        )
        text = (resp.text or "").strip()
        if not text:
            return None
        upper = text.upper()
        if upper == "[BLANK]" or "[BLANK]" in upper and len(text) < 25:
            return {
                "text": "",
                "blank": True,
                "unsupported_language": False,
                "provider": resp.provider,
                "model": resp.model,
                "reason": reason,
            }
        if "[UNSUPPORTED_LANGUAGE]" in upper:
            return {
                "text": text,
                "blank": False,
                "unsupported_language": True,
                "provider": resp.provider,
                "model": resp.model,
                "reason": reason,
            }
        return {
            "text": text,
            "blank": False,
            "unsupported_language": False,
            "provider": resp.provider,
            "model": resp.model,
            "reason": reason,
        }
    except Exception as exc:
        logger.warning("Selective Vision OCR failed on page %d (%s); preserving fallback text: %s", page_index + 1, reason, exc)
        return None
