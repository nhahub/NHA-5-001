"""AI text refinement & administrative noise removal preserving original extracted text (Step 3B)."""
from __future__ import annotations

from collections import Counter
import logging
import re
from typing import Any, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .schemas import ExtractedPage

logger = logging.getLogger(__name__)

_PAGE_NUM_LINE_RE = re.compile(
    r"^\s*(?:page\s*\d+(?:\s*(?:of|/)\s*\d+)?|\d+\s*/\s*\d+|-\s*\d+\s*-)\s*$",
    re.IGNORECASE,
)
_DIGIT_NORM_RE = re.compile(r"\d+")

REFINEMENT_SYSTEM_PROMPT = (
    "You are an Academic Text Normalization Engine. Clean raw PDF/OCR text from a single English course page. "
    "REMOVE ONLY administrative boilerplate: standalone page numbers, repeated running headers/footers, slide dates, lecturer/author banners, and watermarks. "
    "STRICTLY PRESERVE: course and section headings, all scientific definitions, explanations, step-by-step derivations, examples, mathematical equations, programming code, and tables. "
    "Format mathematical expressions in clean LaTeX ($...$ inline, $$...$$ display) and programming code in language-tagged fenced blocks (e.g. ```python). "
    "NEVER summarize, truncate explanations, or invent missing scientific facts. Output ONLY the cleaned page text."
)


def strip_repeated_headers_footers(page_texts: List[str]) -> List[str]:
    """Deterministically strip standalone page numbers and repeated header/footer boilerplate across pages."""
    if not page_texts:
        return []
    line_freq: Counter[str] = Counter()
    threshold = max(2, (len(page_texts) + 1) // 2) if len(page_texts) >= 2 else 999
    if len(page_texts) >= 2:
        for txt in page_texts:
            lines = [ln.strip() for ln in (txt or "").splitlines() if ln.strip()]
            edge_lines = set()
            for ln in lines[:2] + lines[-2:]:
                if len(ln) <= 90:
                    norm = _DIGIT_NORM_RE.sub("#", ln).casefold()
                    if norm:
                        edge_lines.add(norm)
            for norm in edge_lines:
                line_freq[norm] += 1

    cleaned_pages: List[str] = []
    for txt in page_texts:
        kept: List[str] = []
        raw_lines = (txt or "").splitlines()
        total = len(raw_lines)
        for idx, raw_ln in enumerate(raw_lines):
            stripped = raw_ln.strip()
            if _PAGE_NUM_LINE_RE.match(stripped):
                continue
            is_edge = idx < 2 or idx >= max(0, total - 2)
            if is_edge and len(stripped) <= 90 and len(page_texts) >= 2:
                norm = _DIGIT_NORM_RE.sub("#", stripped).casefold()
                if line_freq.get(norm, 0) >= threshold:
                    continue
            kept.append(raw_ln)
        cleaned_pages.append("\n".join(kept).strip())
    return cleaned_pages


def _passes_retention_guard(original: str, refined: str) -> bool:
    """Prevent destructive summarization or empty overrides."""
    if not refined or not refined.strip():
        return False
    orig_alnum = len(re.sub(r"\W+", "", original))
    ref_alnum = len(re.sub(r"\W+", "", refined))
    if orig_alnum >= 80 and ref_alnum < max(20, int(orig_alnum * 0.45)):
        return False
    return True


def refine_extracted_pages(
    pages: List["ExtractedPage"],
    llm_gateway: Optional[Any] = None,
) -> None:
    """Populate `page.refined_text` without modifying original `page.text`."""
    if not pages:
        return

    raw_texts = [p.text or "" for p in pages]
    denoised_texts = strip_repeated_headers_footers(raw_texts)

    for page, raw, denoised in zip(pages, raw_texts, denoised_texts):
        if page.page_classification == "blank" or page.needs_review or not denoised.strip():
            continue
        if denoised != raw.strip():
            page.refined_text = denoised
            page.quality_flags["noise_stripped"] = True

    gateway = llm_gateway
    if gateway is None:
        from Backend.services.llm_gateway import LLMGateway
        gateway = LLMGateway()

    if not gateway.is_enabled("long_context"):
        return

    for page, raw, denoised in zip(pages, raw_texts, denoised_texts):
        if page.page_classification == "blank" or page.needs_review or len(denoised.strip()) < 25:
            continue
        candidate = denoised
        try:
            resp = gateway.generate_text(
                system_prompt=REFINEMENT_SYSTEM_PROMPT,
                user_prompt=f"Page {page.page_number} extracted text:\n{candidate[:8000]}",
                profile="long_context",
                temperature=0.1,
                max_tokens=4096,
            )
            refined = (resp.text or "").strip()
            if _passes_retention_guard(candidate, refined):
                page.refined_text = refined
                page.quality_flags["ai_refined"] = True
                page.quality_flags["refinement_provider"] = resp.provider
                page.quality_flags["refinement_model"] = resp.model
        except Exception as exc:
            logger.warning("AI text refinement skipped on page %d; using deterministic text: %s", page.page_number, exc)
