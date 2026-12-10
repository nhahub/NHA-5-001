"""
Repeatable V2 Baseline Quality & Regression Evaluation Runner (T02).

Runs entirely against isolated in-memory SQLite databases and deterministic
English source fixtures in Backend/tests/fixtures/v2_baseline_fixtures.py.
Never mutates Database/eduvance.db or makes external network calls.

Usage:
    .venv\\Scripts\\python.exe Backend\\scripts\\run_v2_baseline_eval.py
    .venv\\Scripts\\python.exe Backend\\scripts\\run_v2_baseline_eval.py --json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from uuid import UUID, uuid4

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, func, select, text
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from AI_Modules.CourseDesign.course_designer import CourseDesigner
from AI_Modules.CourseDesign.pipeline import CourseDesignPipeline
from AI_Modules.Extraction.concept_extractor import ConceptExtractor
from AI_Modules.Extraction.chunker import DocumentChunker
from AI_Modules.Extraction.pdf_validator import PDFValidator
from AI_Modules.Extraction.pipeline import ContentExtractionPipeline
from AI_Modules.Extraction.text_extractor import TextExtractor
from Backend.tests.fixtures.v2_legacy_retriever import CourseRetriever
from AI_Modules.Tutor_RAG.schemas import TutorQueryRequest
from AI_Modules.Tutor_RAG.tutor_engine import TutorEngine
from Backend.core.config import Settings
from Backend.services.llm_gateway import LLMGateway
from Backend.tests.fixtures.v2_baseline_fixtures import (
    CORRUPT_PDF_BYTES,
    DOC_12_TOPIC_SYLLABUS_PAGES,
    DOC_CONSENSUS_PAGES,
    DOC_MIXED_NATIVE_PAGE,
    DOC_MIXED_SCANNED_PAGE,
    DOC_SCANNED_PAGES,
    DOC_STORAGE_PAGES,
    GOLDEN_LEXICAL_QUESTIONS,
    GOLDEN_OOS_QUESTIONS,
    GOLDEN_PARAPHRASE_QUESTIONS,
    make_encrypted_pdf,
    make_mixed_pdf,
    make_native_pdf,
    make_scanned_pdf,
)
from Database.models.all_models import ContentChunk, Course, Document, Lesson, Module, Quiz, User, VideoAsset


def _normalized_text(text_val: str) -> str:
    return " ".join((text_val or "").split())


def compute_char_similarity(reference: str, hypothesis: str) -> float:
    """Return sequence similarity in [0.0, 1.0] as a baseline proxy alongside 1 - CER."""
    ref_norm = _normalized_text(reference)
    hyp_norm = _normalized_text(hypothesis)
    if not ref_norm and not hyp_norm:
        return 1.0
    if not ref_norm or not hyp_norm:
        return 0.0
    return round(SequenceMatcher(None, ref_norm, hyp_norm).ratio(), 4)


def _create_isolated_session() -> Session:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
    with engine.begin() as conn:
        cfg.attributes["connection"] = conn
        command.upgrade(cfg, "head")
    return Session(engine)


def _evaluate_extraction_baseline() -> Dict[str, Any]:
    # Keep the historical V1 comparison explicit after production OCR is enabled.
    validator = PDFValidator(max_pages=50, min_avg_chars_per_page=100.0, min_total_chars=150, allow_ocr=False)
    extractor = TextExtractor(validator=validator, ocr_enabled=False)

    consensus_pdf = make_native_pdf(DOC_CONSENSUS_PAGES)
    storage_pdf = make_native_pdf(DOC_STORAGE_PAGES)
    scanned_pdf = make_scanned_pdf(DOC_SCANNED_PAGES)
    mixed_pdf = make_mixed_pdf(DOC_MIXED_NATIVE_PAGE, DOC_MIXED_SCANNED_PAGE)
    encrypted_pdf = make_encrypted_pdf(DOC_MIXED_NATIVE_PAGE)
    sparse_only_pdf = make_native_pdf([["Appendix A: Errata."]])

    consensus_pages = extractor.extract_pages(consensus_pdf)
    storage_pages = extractor.extract_pages(storage_pdf)

    char_accuracies: List[float] = []
    for ref_lines, ext_page in zip(DOC_CONSENSUS_PAGES, consensus_pages):
        char_accuracies.append(compute_char_similarity(" ".join(ref_lines), ext_page.text))
    for ref_lines, ext_page in zip(DOC_STORAGE_PAGES, storage_pages):
        char_accuracies.append(compute_char_similarity(" ".join(ref_lines), ext_page.text))

    scanned_val = validator.validate(scanned_pdf)
    mixed_val = validator.validate(mixed_pdf)
    sparse_val = validator.validate(sparse_only_pdf)
    encrypted_val = validator.validate(encrypted_pdf)
    corrupt_val = validator.validate(CORRUPT_PDF_BYTES)

    mixed_extracted_pages = extractor.extract_pages(mixed_pdf) if mixed_val.is_valid else []

    return {
        "native_docs_pages_expected": len(DOC_CONSENSUS_PAGES) + len(DOC_STORAGE_PAGES),
        "native_docs_pages_extracted": len(consensus_pages) + len(storage_pages),
        "native_page_retention_rate": round(
            (len(consensus_pages) + len(storage_pages)) / (len(DOC_CONSENSUS_PAGES) + len(DOC_STORAGE_PAGES)),
            4,
        ),
        "native_mean_char_similarity": round(sum(char_accuracies) / len(char_accuracies), 4),
        "scanned_pdf_valid_in_v1": scanned_val.is_valid,
        "scanned_pdf_pages_retained_in_v1": 0 if not scanned_val.is_valid else scanned_val.page_count,
        "scanned_pdf_rejection_reason": scanned_val.error_message,
        "mixed_pdf_valid_in_v1": mixed_val.is_valid,
        "mixed_pdf_page2_chars_in_v1": mixed_extracted_pages[1].char_count if len(mixed_extracted_pages) > 1 else 0,
        "sparse_page_rejected_in_v1": not sparse_val.is_valid,
        "encrypted_rejected": not encrypted_val.is_valid,
        "corrupt_rejected": not corrupt_val.is_valid,
    }


def _has_concept_cycles(concepts: Sequence[Any]) -> bool:
    names = {c.name for c in concepts}
    adj = {
        c.name: [p for p in (c.prerequisite_names or []) if p in names]
        for c in concepts
    }
    visited: set[str] = set()
    stack: set[str] = set()

    def dfs(node: str) -> bool:
        visited.add(node)
        stack.add(node)
        for nxt in adj.get(node, []):
            if nxt not in visited and dfs(nxt):
                return True
            if nxt in stack:
                return True
        stack.remove(node)
        return False

    return any(dfs(cname) for cname in names if cname not in visited)


def _evaluate_curriculum_and_rag(session: Session, retriever=None) -> Dict[str, Any]:
    offline_gw = LLMGateway(settings=Settings(_env_file=None, LLM_ENABLED=False))
    extraction_pipeline = ContentExtractionPipeline(
        chunker=DocumentChunker(preserve_sparse=False),
        concept_extractor=ConceptExtractor(llm_gateway=offline_gw)
    )
    design_pipeline = CourseDesignPipeline(
        designer=CourseDesigner(llm_gateway=offline_gw)
    )

    user = User(email="baseline_t02@example.com", password_hash="hash", full_name="Baseline User")
    other_user = User(email="other_t02@example.com", password_hash="hash", full_name="Other User")
    session.add_all([user, other_user])
    session.flush()

    course = Course(
        user_id=user.id,
        title="Distributed Consensus & Storage Systems",
        domain="Distributed Systems",
        status="DRAFT",
    )
    other_course = Course(
        user_id=other_user.id,
        title="Isolated Unrelated Course",
        domain="Biology",
        status="APPROVED",
    )
    session.add_all([course, other_course])
    session.flush()

    consensus_bytes = make_native_pdf(DOC_CONSENSUS_PAGES)
    storage_bytes = make_native_pdf(DOC_STORAGE_PAGES)

    doc1 = Document(
        course_id=course.id,
        filename="consensus_lecture.pdf",
        file_path="uploads/consensus_lecture.pdf",
        file_hash_sha256="a" * 64,
        page_count=len(DOC_CONSENSUS_PAGES),
        file_size_bytes=len(consensus_bytes),
        upload_status="UPLOADED",
    )
    doc2 = Document(
        course_id=course.id,
        filename="storage_notes.pdf",
        file_path="uploads/storage_notes.pdf",
        file_hash_sha256="b" * 64,
        page_count=len(DOC_STORAGE_PAGES),
        file_size_bytes=len(storage_bytes),
        upload_status="UPLOADED",
    )
    session.add_all([doc1, doc2])
    session.flush()

    extraction_out = extraction_pipeline.process_course_documents(
        course_id=UUID(course.id),
        documents=[(UUID(doc1.id), consensus_bytes), (UUID(doc2.id), storage_bytes)],
        session=session,
        persist=True,
    )
    design_out = design_pipeline.process_course_curriculum(
        extraction_output=extraction_out,
        session=session,
        persist=True,
    )

    # Test flexible curriculum generation (T11+) AND keep explicit historical V1 fixed-cap comparison
    syllabus_bytes = make_native_pdf(DOC_12_TOPIC_SYLLABUS_PAGES)
    syllabus_course_id = uuid4()
    syllabus_doc_id = uuid4()
    syllabus_ext = extraction_pipeline.process_course_documents(
        course_id=syllabus_course_id,
        documents=[(syllabus_doc_id, syllabus_bytes)],
        session=None,
        persist=False,
    )
    syllabus_design = design_pipeline.process_course_curriculum(
        extraction_output=syllabus_ext,
        session=None,
        persist=False,
    )
    v1_capped_pipeline = CourseDesignPipeline(
        designer=CourseDesigner(
            min_modules=2,
            max_modules=4,
            min_lessons_per_module=1,
            max_lessons_per_module=3,
            llm_gateway=offline_gw,
        )
    )
    syllabus_design_v1 = v1_capped_pipeline.process_course_curriculum(
        extraction_output=syllabus_ext,
        session=None,
        persist=False,
    )

    lesson_models = session.scalars(
        select(Lesson).join(Module).filter(Module.course_id == course.id)
    ).all()
    covered_concept_ids = {
        str(cid)
        for mod in design_out.modules
        for les in mod.lessons
        for cid in les.target_concept_ids
    }
    total_concepts = len(extraction_out.concepts)

    curriculum_metrics = {
        "multi_doc_chunks": len(extraction_out.chunks),
        "multi_doc_concepts": total_concepts,
        "multi_doc_modules": len(design_out.modules),
        "multi_doc_lessons": sum(len(m.lessons) for m in design_out.modules),
        "multi_doc_concept_coverage": round(
            len(covered_concept_ids) / total_concepts if total_concepts else 0.0,
            4,
        ),
        "prerequisite_cycles_detected": _has_concept_cycles(extraction_out.concepts),
        "written_lesson_body_persisted_ratio": 0.0 if all(not hasattr(l, "study_content") for l in lesson_models) else 1.0,
        "twelve_topic_syllabus_chunks": len(syllabus_ext.chunks),
        "twelve_topic_modules_in_v1": len(syllabus_design_v1.modules),
        "twelve_topic_max_lessons_per_module_in_v1": max(
            (len(m.lessons) for m in syllabus_design_v1.modules),
            default=0,
        ),
        "twelve_topic_modules_flexible": len(syllabus_design.modules),
        "twelve_topic_max_lessons_flexible": max(
            (len(m.lessons) for m in syllabus_design.modules),
            default=0,
        ),
    }

    # RAG & Tutor Evaluation
    retriever = retriever or CourseRetriever()
    tutor = TutorEngine(retriever=retriever)
    course_uuid = UUID(course.id)
    other_uuid = UUID(other_course.id)

    def eval_in_scope(items: Sequence[Dict[str, Any]], label: str) -> Dict[str, Any]:
        ret_hits_top3 = 0
        ret_hits_top8 = 0
        tutor_grounded = 0
        tutor_page_valid = 0
        latencies: List[float] = []

        for item in items:
            query = str(item["query"])
            exp_doc = str(item["expected_doc"])
            exp_pages = set(int(p) for p in item["expected_pages"])
            exp_kws = [str(k).lower() for k in item["expected_keywords"]]

            top3 = retriever.retrieve_chunks(session, course_uuid, query, top_k=3)
            top8 = retriever.retrieve_chunks(session, course_uuid, query, top_k=8)

            if any(c.document_name == exp_doc and c.page_number in exp_pages for c in top3):
                ret_hits_top3 += 1
            if any(c.document_name == exp_doc and c.page_number in exp_pages for c in top8):
                ret_hits_top8 += 1

            t0 = time.perf_counter()
            res = tutor.answer_query(session, course_uuid, TutorQueryRequest(query=query))
            latencies.append(time.perf_counter() - t0)

            page_ok = any(c.document_name == exp_doc and c.page_number in exp_pages for c in res.citations)
            haystack = " ".join([res.answer] + [c.matched_text_excerpt for c in res.citations]).lower()
            kw_ok = any(kw in haystack for kw in exp_kws)

            if page_ok:
                tutor_page_valid += 1
            if not res.is_abstention and page_ok and kw_ok:
                tutor_grounded += 1

        n = len(items)
        return {
            "group": label,
            "count": n,
            "bm25_recall_at_3": round(ret_hits_top3 / n, 4),
            "bm25_recall_at_8": round(ret_hits_top8 / n, 4),
            "tutor_citation_page_validity": round(tutor_page_valid / n, 4),
            "tutor_grounded_rate": round(tutor_grounded / n, 4),
            "mean_latency_ms": round((sum(latencies) / n) * 1000.0, 2),
        }

    lexical_metrics = eval_in_scope(GOLDEN_LEXICAL_QUESTIONS, "lexical_in_scope")
    paraphrase_metrics = eval_in_scope(GOLDEN_PARAPHRASE_QUESTIONS, "paraphrase_in_scope")

    abstained = 0
    for item in GOLDEN_OOS_QUESTIONS:
        res = tutor.answer_query(session, course_uuid, TutorQueryRequest(query=str(item["query"])))
        if res.is_abstention:
            abstained += 1

    # Cross-course isolation verification
    isolated_chunks = retriever.retrieve_chunks(
        session,
        other_uuid,
        GOLDEN_LEXICAL_QUESTIONS[0]["query"],
        top_k=5,
    )
    isolated_tutor = tutor.answer_query(
        session,
        other_uuid,
        TutorQueryRequest(query=str(GOLDEN_LEXICAL_QUESTIONS[0]["query"])),
    )

    rag_metrics = {
        "lexical": lexical_metrics,
        "paraphrase": paraphrase_metrics,
        "out_of_scope_abstention_rate": round(abstained / len(GOLDEN_OOS_QUESTIONS), 4),
        "cross_course_chunks_leaked": len(isolated_chunks),
        "cross_course_tutor_abstained": isolated_tutor.is_abstention,
    }

    return {"curriculum": curriculum_metrics, "rag": rag_metrics}


def _read_only_db_snapshot() -> Optional[Dict[str, Any]]:
    import sqlite3

    db_path = PROJECT_ROOT / "Database" / "eduvance.db"
    if not db_path.exists():
        return None
    ro_uri = f"file:{db_path.as_posix()}?mode=ro"
    engine = create_engine(
        "sqlite://",
        creator=lambda: sqlite3.connect(ro_uri, uri=True, check_same_thread=False),
    )
    with engine.connect() as conn:
        rev = conn.execute(text("SELECT version_num FROM alembic_version")).scalar()
        courses = conn.execute(select(func.count()).select_from(Course)).scalar()
        lessons = conn.execute(select(func.count()).select_from(Lesson)).scalar()
        videos = conn.execute(select(func.count()).select_from(VideoAsset)).scalar()
        quizzes = conn.execute(select(func.count()).select_from(Quiz)).scalar()
        chunks = conn.execute(select(func.count()).select_from(ContentChunk)).scalar()
    return {
        "db_path": str(db_path),
        "alembic_revision": rev,
        "courses": courses,
        "lessons": lessons,
        "video_assets": videos,
        "quizzes": quizzes,
        "content_chunks": chunks,
    }


def run_baseline_evaluation() -> Dict[str, Any]:
    """Run all isolated T02 baseline checks and return structured quantitative metrics."""
    extraction_metrics = _evaluate_extraction_baseline()
    with _create_isolated_session() as session:
        curriculum_and_rag = _evaluate_curriculum_and_rag(session)

    db_snapshot = _read_only_db_snapshot()
    return {
        "task": "T02",
        "language_scope": "English-only",
        "budgets": {"max_documents": 3, "max_pages_total": 50, "max_upload_size_mb": 50},
        "extraction": extraction_metrics,
        "curriculum": curriculum_and_rag["curriculum"],
        "rag": curriculum_and_rag["rag"],
        "read_only_db_snapshot": db_snapshot,
    }


def _format_summary(report: Dict[str, Any]) -> str:
    ext = report["extraction"]
    cur = report["curriculum"]
    rag = report["rag"]
    lex = rag["lexical"]
    para = rag["paraphrase"]
    lines = [
        "=== Eduvance AI V2 Baseline Evaluation (T02) ===",
        f"Scope: {report['language_scope']} | Budgets: {report['budgets']}",
        f"[Extraction/OCR] Native retention={ext['native_page_retention_rate']*100:.1f}% "
        f"({ext['native_docs_pages_extracted']}/{ext['native_docs_pages_expected']}), "
        f"char_sim={ext['native_mean_char_similarity']:.4f}, "
        f"scanned_valid_in_v1={ext['scanned_pdf_valid_in_v1']}, "
        f"mixed_p2_chars={ext['mixed_pdf_page2_chars_in_v1']}, "
        f"sparse_rejected={ext['sparse_page_rejected_in_v1']}, "
        f"encrypted_rejected={ext['encrypted_rejected']}, corrupt_rejected={ext['corrupt_rejected']}",
        f"[Curriculum] MultiDoc: {cur['multi_doc_modules']} modules / {cur['multi_doc_lessons']} lessons, "
        f"concept_cov={cur['multi_doc_concept_coverage']*100:.1f}%, cycles={cur['prerequisite_cycles_detected']}, "
        f"written_body_ratio={cur['written_lesson_body_persisted_ratio']*100:.1f}% | "
        f"12-topic syllabus capped at modules={cur['twelve_topic_modules_in_v1']}, "
        f"max_lessons={cur['twelve_topic_max_lessons_per_module_in_v1']}",
        f"[RAG/Lexical-10] Recall@3={lex['bm25_recall_at_3']*100:.1f}%, "
        f"Recall@8={lex['bm25_recall_at_8']*100:.1f}%, "
        f"TutorGrounded={lex['tutor_grounded_rate']*100:.1f}%, "
        f"PageValid={lex['tutor_citation_page_validity']*100:.1f}%",
        f"[RAG/Paraphrase-10] Recall@3={para['bm25_recall_at_3']*100:.1f}%, "
        f"Recall@8={para['bm25_recall_at_8']*100:.1f}%, "
        f"TutorGrounded={para['tutor_grounded_rate']*100:.1f}%, "
        f"PageValid={para['tutor_citation_page_validity']*100:.1f}%",
        f"[RAG/Safety] OOS Abstention={rag['out_of_scope_abstention_rate']*100:.1f}%, "
        f"CrossCourseLeaks={rag['cross_course_chunks_leaked']}",
    ]
    if report["read_only_db_snapshot"]:
        snap = report["read_only_db_snapshot"]
        lines.append(
            f"[Read-Only DB Snapshot] rev={snap['alembic_revision']}, courses={snap['courses']}, "
            f"lessons={snap['lessons']}, videos={snap['video_assets']}, quizzes={snap['quizzes']}, "
            f"chunks={snap['content_chunks']}"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run isolated T02 baseline evaluation.")
    parser.add_argument("--json", action="store_true", help="Print full JSON metrics report.")
    args = parser.parse_args()

    report = run_baseline_evaluation()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(_format_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
