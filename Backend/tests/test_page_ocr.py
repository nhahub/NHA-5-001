"""T08 page retention, live offline OCR, bounded failures and provenance."""
import io
from pathlib import Path
import subprocess
import sys
import time
from uuid import uuid4

from pypdf import PdfReader, PdfWriter
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from AI_Modules.Extraction.text_extractor import TextExtractor
from AI_Modules.Extraction.pdf_validator import PDFValidator
from AI_Modules.Extraction.ocr_runner import OCRRunner, OCRFailure
from AI_Modules.Extraction.pipeline import ContentExtractionPipeline, ExtractionReviewRequired
from AI_Modules.Extraction.persistence import ExtractionPersistenceService
from AI_Modules.Extraction.chunker import DocumentChunker
from Backend.services.workflow_controller import WorkflowController
from Backend.tests.test_job_coordinator import env
from Backend.tests.test_scope_acceptance import app
from Backend.tests.fixtures.v2_baseline_fixtures import (
    make_native_pdf, make_scanned_pdf, make_mixed_pdf, make_blank_scanned_pdf,
    make_encrypted_pdf, DOC_SCANNED_PAGES, DOC_MIXED_NATIVE_PAGE, DOC_MIXED_SCANNED_PAGE)
from Backend.scripts.benchmark_ocr_t07 import compute_cer
from Database.models.all_models import Document, DocumentPage, DocumentRevision, Course, WorkflowTask


def test_live_scanned_and_mixed_pdf_pages_retain_anchors():
    for data, expected in (
        (make_scanned_pdf(DOC_SCANNED_PAGES), DOC_SCANNED_PAGES),
        (make_mixed_pdf(DOC_MIXED_NATIVE_PAGE, DOC_MIXED_SCANNED_PAGE), [DOC_MIXED_NATIVE_PAGE, DOC_MIXED_SCANNED_PAGE]),
    ):
        assert PDFValidator().validate(data).is_valid
        pages = TextExtractor().extract_pages(data)
        assert [page.page_number for page in pages] == [1, 2]
        for page, lines in zip(pages, expected):
            assert compute_cer(" ".join(lines), page.text) <= 0.05
            assert not page.needs_review
        assert pages[1].page_classification == "ocr"
        assert pages[1].engine_name == "rapidocr"
        assert pages[1].confidence >= 0.65
        assert pages[1].bounding_boxes
        chunks = DocumentChunker().chunk_pages(pages, uuid4())
        assert {chunk.page_number for chunk in chunks} == {1, 2}


@pytest.mark.parametrize("data", [make_native_pdf([[]]), make_blank_scanned_pdf()], ids=["native-blank", "scanned-blank"])
def test_blank_page_is_retained_without_invented_chunk(data):
    pages = TextExtractor().extract_pages(data)
    assert len(pages) == 1
    assert pages[0].page_classification == "blank"
    assert pages[0].text == "" and not pages[0].needs_review
    assert DocumentChunker().chunk_pages(pages, uuid4()) == []


def test_sparse_native_text_and_unicode_are_preserved():
    class NoOCR:
        def recognize(self, *args):
            pytest.fail("Sparse native text without images should not be replaced by OCR")
    pages = TextExtractor(ocr_runner=NoOCR()).extract_pages(make_native_pdf([["Errata."], ["APPENDIX"]]))
    assert [p.page_classification for p in pages] == ["sparse_native", "sparse_native"]
    chunks = DocumentChunker().chunk_pages(pages, uuid4())
    assert [c.text_content for c in chunks] == ["Errata.", "APPENDIX"]
    assert TextExtractor.clean_text("café — ‘text’\r\nco-\noperate\u00ad\x00") == "café — ‘text’\ncooperate"


def test_same_page_mixed_content_preserves_native_text():
    writer = PdfWriter()
    page = PdfReader(io.BytesIO(make_scanned_pdf([DOC_SCANNED_PAGES[0]]))).pages[0]
    page.merge_page(PdfReader(io.BytesIO(make_native_pdf([["Native caption."]]))).pages[0])
    writer.add_page(page)
    stream = io.BytesIO(); writer.write(stream)
    class MixedOCR:
        def recognize(self, *args):
            return dict(text="Native caption.\nPrinted image text.", confidence=0.99, boxes=[], engine="test", version="1", blank=False)
    result = TextExtractor(ocr_runner=MixedOCR()).extract_pages(stream.getvalue())[0]
    assert result.page_classification == "mixed"
    assert result.text == "Native caption.\nPrinted image text."


def test_real_subprocess_timeout_is_bounded(monkeypatch):
    original = subprocess.run
    def slow_process(command, **kwargs):
        return original([sys.executable, "-c", "import time; time.sleep(60)"], **kwargs)
    monkeypatch.setattr(subprocess, "run", slow_process)
    start = time.monotonic()
    with pytest.raises(OCRFailure, match="ocr_timeout"):
        OCRRunner(timeout_seconds=0.2).recognize(b"test", 0)
    assert time.monotonic() - start < 4


@pytest.mark.parametrize("reason", ["ocr_timeout", "ocr_model_missing"])
def test_failure_retains_every_page_without_fabrication(reason):
    class FailedOCR:
        def recognize(self, *args):
            raise OCRFailure(reason)
    pages = TextExtractor(ocr_runner=FailedOCR()).extract_pages(make_scanned_pdf(DOC_SCANNED_PAGES))
    assert len(pages) == 2
    assert all(p.text == "" and p.needs_review and p.quality_flags[reason] for p in pages)
    seen = []
    pipeline = ContentExtractionPipeline(extractor=TextExtractor(ocr_runner=FailedOCR()))
    with pytest.raises(ExtractionReviewRequired):
        pipeline.process_course_documents(uuid4(), [(uuid4(), make_scanned_pdf(DOC_SCANNED_PAGES))],
                                          page_observer=lambda doc, pages: seen.extend(pages))
    assert len(seen) == 2


def test_corrupt_and_encrypted_pdf_rejected_before_ocr():
    for data in (b"not a PDF", make_encrypted_pdf(DOC_MIXED_NATIVE_PAGE)):
        assert not PDFValidator().validate(data).is_valid
        with pytest.raises(ValueError, match="PDF validation failed"):
            TextExtractor().extract_pages(data)


def test_uncertain_pages_persist_across_sessions_and_block_approval(env, monkeypatch):
    engine, storage, owner, _, ids = env
    data = make_scanned_pdf(DOC_SCANNED_PAGES)
    document_id = str(uuid4())
    path = storage.get_upload_dir(ids[0]) / "scan.pdf"
    path.write_bytes(data)
    with Session(engine) as session:
        document = Document(id=document_id, course_id=ids[0], filename="scan.pdf",
            file_path=path.relative_to(storage.base_dir).as_posix(), file_hash_sha256=storage.compute_sha256(data),
            page_count=2, file_size_bytes=len(data))
        session.add(document); session.flush()
        session.add(DocumentRevision(document_id=document_id, version_number=2, state="ACTIVE",
            filename=document.filename, file_path=document.file_path, file_hash_sha256=document.file_hash_sha256,
            page_count=2, file_size_bytes=len(data)))
        session.commit()
    def low_confidence(*args):
        return dict(text="Uncertain source text.", confidence=0.4, boxes=[], engine="test", version="1", blank=False)
    monkeypatch.setattr(OCRRunner, "recognize", low_confidence)
    with Session(engine) as session:
        WorkflowController().run_content(session, ids[0], storage)
    with Session(engine) as session:
        pages = session.scalars(select(DocumentPage).where(DocumentPage.document_id == document_id).order_by(DocumentPage.page_number)).all()
        assert [p.page_number for p in pages] == [1, 2]
        assert all(p.source_version == 2 and p.needs_review and p.confidence == 0.4 for p in pages)
        assert session.get(Document, document_id).upload_status == "NEEDS_REVIEW"
        task = session.scalar(select(WorkflowTask).where(WorkflowTask.course_id == ids[0]))
        assert task.status == "FAILED" and task.retry_count == 0
        course = session.get(Course, ids[0])
        assert course.status == "FAILED"
        from Backend.review import validate_saved_outline
        with pytest.raises(ValueError, match="extraction review"):
            validate_saved_outline(session, course)
        # Retry updates the same version/page records rather than duplicating them.
        WorkflowController().run_content(session, ids[0], storage)
        assert len(session.scalars(select(DocumentPage)).all()) == 2


def test_page_persistence_rejects_foreign_course(env):
    engine, _, owner, _, ids = env
    with Session(engine) as session:
        document = Document(course_id=ids[0], filename="a.pdf", file_path="a.pdf", file_hash_sha256="a" * 64,
                            page_count=1, file_size_bytes=100)
        session.add(document); session.commit()
        with pytest.raises(ValueError, match="does not belong"):
            ExtractionPersistenceService().save_document_pages(session, ids[1], document.id, [])


def test_scanned_upload_reaches_outline_with_persisted_pages(app):
    client, engine, storage, headers, course = app
    data = make_scanned_pdf([[
        "Asset Management is defined as the systematic inventory and identification",
        "of organizational systems and data feeds.",
        "Risk Assessment refers to the evaluation of threats and vulnerabilities",
        "across infrastructure components.",
        "Risk Assessment requires Asset Management.",
    ]])
    base = f"/api/v1/courses/{course}"
    response = client.post(base + "/documents", headers=headers[0],
        files=[("files", ("scan.pdf", data, "application/pdf"))])
    assert response.status_code == 201, response.text
    assert client.post(base + "/process", headers=headers[0]).status_code == 202
    status = client.get(base + "/workflow", headers=headers[0]).json()
    assert status["course_status"] == "APPROVED", status
    with Session(engine) as session:
        pages = session.scalars(select(DocumentPage).join(Document).where(Document.course_id == course)).all()
        assert len(pages) == 1
        assert pages[0].extraction_method == "OCR"
        assert not pages[0].needs_review and pages[0].confidence >= 0.65
        assert session.scalar(select(Document).where(Document.course_id == course)).upload_status == "EXTRACTED"


def test_orientation_recovery_and_sparse_scan_keep_page_coordinates():
    from Backend.scripts.run_t23_journey import wrapped_reference_pages
    lines = wrapped_reference_pages()[1]
    data = make_scanned_pdf([lines, ["Appendix A: Errata."]])
    pages = TextExtractor().extract_pages(data)
    assert [p.page_number for p in pages] == [1, 2]
    for page, expected in zip(pages, [" ".join(lines), "Appendix A: Errata."]):
        assert compute_cer(expected, page.text) <= 0.05
        assert not page.needs_review
        assert page.bounding_boxes
    # Cropping must not move citation boxes to the cropped-image origin.
    points = pages[1].bounding_boxes[0]["points"]
    assert min(point[0] for point in points) > 75
    assert min(point[1] for point in points) > 100


def test_upside_down_scan_still_uses_orientation_correction():
    data = make_scanned_pdf([DOC_SCANNED_PAGES[0]])
    reader = PdfReader(io.BytesIO(data))
    writer = PdfWriter()
    writer.add_page(reader.pages[0].rotate(180))
    stream = io.BytesIO(); writer.write(stream)
    page = TextExtractor().extract_pages(stream.getvalue())[0]
    assert compute_cer(" ".join(DOC_SCANNED_PAGES[0]), page.text) <= 0.05
    assert not page.needs_review


def test_native_slide_text_is_not_blocked_by_decorative_images():
    text = "Healthcare: AI-assisted diagnostics detect tumors in MRI scans and support clinical decisions."
    writer = PdfWriter()
    page = PdfReader(io.BytesIO(make_scanned_pdf([["Decorative graphic"]]))).pages[0]
    page.merge_page(PdfReader(io.BytesIO(make_native_pdf([[text]]))).pages[0])
    writer.add_page(page); stream = io.BytesIO(); writer.write(stream)
    class NoOCR:
        def recognize(self, *args): pytest.fail("Readable native slide must not be replaced by OCR")
    result = TextExtractor(ocr_runner=NoOCR()).extract_pages(stream.getvalue())[0]
    assert text in result.text and not result.needs_review
    assert result.quality_flags["embedded_images_not_transcribed"]


def test_english_math_notation_does_not_trigger_foreign_language_review():
    class MathOCR:
        def recognize(self, *args):
            return {"text":"Compute the sum using \u03a3 and the gradient angle \u03b8 in the English lecture example.",
                    "confidence":0.95,"boxes":[],"engine":"test","version":"1","blank":False}
    result = TextExtractor(ocr_runner=MathOCR()).extract_pages(make_scanned_pdf([["scan"]]))[0]
    assert not result.needs_review and result.quality_flags["mathematical_notation"]
