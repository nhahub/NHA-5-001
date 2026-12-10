"""
Isolated Regression & Quality-Evaluation Baseline Tests (T02).

Verifies repeatable baseline extraction, curriculum, RAG (lexical, paraphrase,
and out-of-scope abstention), and tenant isolation metrics against isolated
English fixtures without modifying Database/eduvance.db.
"""

from Backend.scripts.run_v2_baseline_eval import run_baseline_evaluation
from Backend.tests.fixtures.v2_baseline_fixtures import (
    GOLDEN_LEXICAL_QUESTIONS,
    GOLDEN_OOS_QUESTIONS,
    GOLDEN_PARAPHRASE_QUESTIONS,
)


def test_v2_baseline_evaluation_isolated_invariants():
    report = run_baseline_evaluation()

    assert report["language_scope"] == "English-only"
    assert report["budgets"] == {
        "max_documents": 3,
        "max_pages_total": 50,
        "max_upload_size_mb": 50,
    }

    ext = report["extraction"]
    assert ext["native_docs_pages_expected"] == 10
    assert ext["native_docs_pages_extracted"] == 10
    assert ext["native_page_retention_rate"] == 1.0
    assert ext["native_mean_char_similarity"] >= 0.95
    # V1 rejects scanned-only and accepts mixed while dropping scanned page 2 text:
    assert ext["scanned_pdf_valid_in_v1"] is False
    assert ext["scanned_pdf_pages_retained_in_v1"] == 0
    assert ext["mixed_pdf_page2_chars_in_v1"] == 0
    assert ext["encrypted_rejected"] is True
    assert ext["corrupt_rejected"] is True

    cur = report["curriculum"]
    # 10 native pages include 1 sparse errata page that DocumentChunker drops in V1:
    assert cur["multi_doc_chunks"] == 9
    assert cur["prerequisite_cycles_detected"] is False
    # Historical V1 comparison vs T11 flexible curriculum output:
    assert cur["twelve_topic_modules_in_v1"] <= 4
    assert cur["twelve_topic_max_lessons_per_module_in_v1"] <= 3
    assert cur["twelve_topic_modules_flexible"] > 4
    assert cur["written_lesson_body_persisted_ratio"] == 0.0

    rag = report["rag"]
    assert rag["lexical"]["count"] == len(GOLDEN_LEXICAL_QUESTIONS) == 10
    assert rag["lexical"]["tutor_grounded_rate"] == 1.0
    assert rag["paraphrase"]["count"] == len(GOLDEN_PARAPHRASE_QUESTIONS) == 10
    assert rag["paraphrase"]["bm25_recall_at_8"] >= rag["paraphrase"]["bm25_recall_at_3"]
    assert rag["cross_course_chunks_leaked"] == 0
    assert rag["cross_course_tutor_abstained"] is True
    assert rag["out_of_scope_abstention_rate"] == 1.0
    assert len(GOLDEN_OOS_QUESTIONS) == 10
