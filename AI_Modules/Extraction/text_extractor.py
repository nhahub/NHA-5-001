"""
Eduvance AI - Page-by-Page Text Extraction Engine
WBS 3.2 - Step 2: Text Extractor

Extracts text from validated PDFs while preserving spatial page boundaries
and cleaning layout artifacts for downstream chunking and grounding.

Owner: Member 2 (Content and RAG Engineer)
"""

import io
import re
import unicodedata
from pathlib import Path
from typing import List, Union, BinaryIO
from pypdf import PdfReader

from .schemas import ExtractedPage
from .pdf_validator import PDFValidator


class TextExtractor:
    """Extracts and normalizes text page-by-page from digital PDF documents."""

    def __init__(self, validator: PDFValidator = None, ocr_runner=None, ocr_enabled=True, llm_gateway=None):
        from .ocr_runner import OCRRunner
        from Backend.services.llm_gateway import LLMGateway
        self.validator = validator or PDFValidator()
        self.ocr_runner = ocr_runner or OCRRunner()
        self.ocr_enabled = ocr_enabled
        self.llm_gateway = llm_gateway if llm_gateway is not None else LLMGateway()

    def extract_pages(self, source: Union[str, Path, bytes, BinaryIO], page_callback=None) -> List[ExtractedPage]:
        """
        Validates the PDF and extracts structured, cleaned pages with page anchors.
        Raises ValueError if validation fails.
        """
        from importlib.metadata import version
        from .ocr_runner import OCRFailure
        from .vision_ocr import classify_vision_need, verify_page_with_vision
        stream = self._to_stream(source)
        stream.seek(0)
        pdf_bytes = stream.read()
        val_result = self.validator.validate(pdf_bytes)
        if not val_result.is_valid:
            raise ValueError(f"PDF validation failed: {val_result.error_message}")
        reader = PdfReader(io.BytesIO(pdf_bytes))
        extracted_pages = []
        for index, page in enumerate(reader.pages):
            flags = {}
            try:
                native = self.clean_text(page.extract_text() or "")
            except Exception:
                native = ""
                flags["native_extraction_failed"] = True
            try:
                has_images = len(page.images) > 0
            except Exception:
                has_images = True
                flags["image_inspection_failed"] = True
            text = native
            ocr_text = ""
            method = "NATIVE"
            classification = "native" if len(native) >= 50 else "sparse_native"
            confidence, boxes, needs_review = None, [], False
            engine, engine_version = "pypdf", version("pypdf")
            if native and len(native) < 50:
                flags["sparse_text"] = True
            # Slide decorations must not replace a readable PDF text layer with
            # OCR guesses. Sparse captions may still accompany scanned content.
            native_readable = sum(c.isalpha() for c in native) >= 20 and "\ufffd" not in native
            needs_ocr = not native or (has_images and len(native) < 50) or "\ufffd" in native or "native_extraction_failed" in flags
            if has_images and native_readable and not needs_ocr:
                flags["native_text_preferred"] = True
                flags["embedded_images_not_transcribed"] = True
            if self.ocr_enabled and needs_ocr:
                flags["supported_scope"] = "printed_english_text_only"
                try:
                    result = self.ocr_runner.recognize(pdf_bytes, index)
                    ocr_text = self.clean_text(result["text"])
                    engine, engine_version = result["engine"], result["version"]
                    confidence, boxes = result.get("confidence"), result.get("boxes", [])
                    if result.get("low_confidence_marks"):
                        flags["low_confidence_visual_marks"] = True
                        flags["low_confidence_visual_mark_count"] = result["low_confidence_marks"]
                    if result.get("blank") and not native:
                        method, classification = "BLANK", "blank"
                    else:
                        method = "MIXED" if native else "OCR"
                        classification = "mixed" if native else "ocr"
                        # Preserve clean native text; add only OCR lines not already present.
                        normalized_native = " ".join(native.casefold().split())
                        additions = [line for line in ocr_text.splitlines()
                                     if " ".join(line.casefold().split()) not in normalized_native]
                        text = "\n".join([native, *additions]).strip() if native else ocr_text
                        if not ocr_text or confidence is None or confidence < 0.65:
                            needs_review, classification = True, "uncertain"
                            flags["empty_ocr" if not ocr_text else "low_ocr_confidence"] = True
                            if not ocr_text:
                                flags["non_text_or_unreadable_visual_content"] = True
                            if native_readable:
                                text, method, classification, needs_review = native, "NATIVE", "sparse_native", False
                                flags["native_text_preserved_after_ocr_warning"] = True
                except OCRFailure as exc:
                    method, classification, needs_review = ("MIXED" if native else "OCR"), "uncertain", True
                    flags[str(exc)] = True
                except OSError:
                    method, classification, needs_review = ("MIXED" if native else "OCR"), "uncertain", True
                    flags["ocr_process_unavailable"] = True
            elif not native:
                classification = "blank"

            vision_reason = classify_vision_need(
                native,
                ocr_text,
                has_images=has_images,
                confidence=confidence,
                needs_review=needs_review,
                flags=flags,
            )
            if vision_reason and self.llm_gateway is not None and self.llm_gateway.is_enabled("vision_ocr"):
                vision_res = verify_page_with_vision(
                    self.llm_gateway,
                    pdf_bytes,
                    index,
                    reason=vision_reason,
                    existing_text=text,
                )
                if vision_res is not None:
                    flags["vision_verified"] = True
                    flags["vision_reason"] = vision_reason
                    flags["vision_provider"] = vision_res["provider"]
                    flags["vision_model"] = vision_res["model"]
                    flags.pop("embedded_images_not_transcribed", None)
                    if vision_res["blank"] and not native:
                        text = ""
                        method, classification, needs_review = "BLANK", "blank", False
                    elif vision_res["unsupported_language"]:
                        flags["unsupported_language"] = True
                        needs_review = True
                    elif vision_res["text"]:
                        # Preserve indentation inside fenced code blocks returned by Vision OCR.
                        text = vision_res["text"].strip() if "```" in vision_res["text"] else self.clean_text(vision_res["text"])
                        method = "MIXED" if native else "VISION_OCR"
                        classification = "mixed" if native else "ocr"
                        needs_review = False
                        engine = f"vision:{vision_res['provider']}"
                        engine_version = vision_res["model"]
                        for err_flag in ("empty_ocr", "low_ocr_confidence", "non_text_or_unreadable_visual_content", "ocr_timeout", "ocr_process_unavailable", "ocr_failed"):
                            flags.pop(err_flag, None)
            letters = [char for char in text if char.isalpha()]
            foreign = [char for char in letters if ord(char) > 127 and "LATIN" not in unicodedata.name(char, "")]
            # Isolated Greek variables in otherwise English technical prose are
            # mathematical notation, not an unsupported-language document.
            math_notation = foreign and len(foreign) <= 20 and len(foreign) / max(1, len(letters)) < 0.1 and all(
                "GREEK" in unicodedata.name(char, "") for char in foreign)
            if math_notation:
                flags["mathematical_notation"] = True
            if foreign and not math_notation:
                flags["unsupported_language"] = True
                needs_review = True
            extracted_pages.append(ExtractedPage(page_number=index + 1, text=text,
                char_count=len(text), word_count=len(text.split()), extraction_method=method,
                page_classification=classification, confidence=confidence, needs_review=needs_review,
                engine_name=engine, engine_version=engine_version, bounding_boxes=boxes, quality_flags=flags))
            if page_callback:
                page_callback(extracted_pages[-1])
        return extracted_pages

    @staticmethod
    def clean_text(raw_text: str) -> str:
        """
        Normalizes extracted text:
        - Resolves Unicode abnormalities (NFKC)
        - Heuristically rejoins hyphenated line breaks (e.g. 'cyber-\nsecurity' -> 'cybersecurity')
        - Normalizes multiple spaces and extraneous newlines
        """
        if not raw_text:
            return ""

        # Normalize unicode characters
        text = unicodedata.normalize("NFKC", raw_text).replace("\u00ad", "")
        text = "".join(c for c in text if c in "\n\r\t" or unicodedata.category(c) != "Cc")

        # Replace Windows carriage returns
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # Reconnect hyphenated words split across lines
        text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)

        # Collapse more than two consecutive newlines into two (preserving paragraph breaks)
        text = re.sub(r"\n{3,}", "\n\n", text)

        # Collapse excessive inline spaces and tabs into a single space
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]

        # Filter out empty lines while preserving paragraph separations
        cleaned_text = "\n".join(lines).strip()

        return cleaned_text

    @staticmethod
    def _to_stream(source: Union[str, Path, bytes, BinaryIO]) -> Union[io.BytesIO, BinaryIO]:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.is_file():
                raise FileNotFoundError(f"Source file not found: {source}")
            return io.BytesIO(path.read_bytes())
        elif isinstance(source, bytes):
            return io.BytesIO(source)
        return source
