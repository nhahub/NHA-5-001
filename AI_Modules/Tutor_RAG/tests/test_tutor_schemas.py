"""
Unit tests for Tutor RAG Agent Schemas (Contract 4 compliance).
Owner: Member 2 (Content and RAG Engineer)
"""

import uuid
import pytest
from pydantic import ValidationError

from AI_Modules.Tutor_RAG.schemas import CitationItem, TutorQueryRequest, TutorResponseOutput


def test_tutor_query_request_valid():
    req = TutorQueryRequest(query="What is supervised learning?", top_k=5)
    assert req.query == "What is supervised learning?"
    assert req.top_k == 5
    assert req.lesson_id is None


def test_tutor_query_request_rejects_empty():
    with pytest.raises(ValidationError):
        TutorQueryRequest(query="   ")


def test_tutor_query_request_bounds():
    with pytest.raises(ValidationError):
        TutorQueryRequest(query="Valid query", top_k=0)

    with pytest.raises(ValidationError):
        TutorQueryRequest(query="Valid query", top_k=20)


def test_citation_item_valid():
    chunk_id = uuid.uuid4()
    item = CitationItem(
        chunk_id=chunk_id,
        document_name="intro_ml.pdf",
        page_number=3,
        matched_text_excerpt="Supervised learning maps inputs to outputs based on labeled pairs.",
    )
    assert item.chunk_id == chunk_id
    assert item.document_name == "intro_ml.pdf"
    assert item.page_number == 3
    assert "Supervised learning" in item.matched_text_excerpt


def test_citation_item_rejects_invalid_page():
    with pytest.raises(ValidationError):
        CitationItem(
            chunk_id=uuid.uuid4(),
            document_name="doc.pdf",
            page_number=0,
            matched_text_excerpt="Some excerpt",
        )


def test_tutor_response_output_grounded_valid():
    chunk_id = uuid.uuid4()
    resp = TutorResponseOutput(
        answer="Supervised learning uses labeled training datasets to train algorithms.",
        is_abstention=False,
        abstention_reason=None,
        confidence_score=0.88,
        citations=[
            CitationItem(
                chunk_id=chunk_id,
                document_name="lecture1.pdf",
                page_number=2,
                matched_text_excerpt="Supervised learning uses labeled training datasets.",
            )
        ],
    )
    assert resp.is_abstention is False
    assert resp.abstention_reason is None
    assert 0.0 <= resp.confidence_score <= 1.0
    assert len(resp.citations) == 1
    assert resp.citations[0].chunk_id == chunk_id


def test_tutor_response_output_abstention_valid():
    resp = TutorResponseOutput(
        answer="I cannot answer this question because the topic is not covered in the uploaded course materials.",
        is_abstention=True,
        abstention_reason="Topic not in course documents.",
        confidence_score=0.15,
        citations=[],
    )
    assert resp.is_abstention is True
    assert resp.confidence_score == 0.15
    assert len(resp.citations) == 0


def test_tutor_response_output_rejects_short_answer():
    with pytest.raises(ValidationError):
        TutorResponseOutput(
            answer="No.",
            is_abstention=True,
            confidence_score=0.0,
            citations=[],
        )


def test_tutor_response_output_confidence_bounds():
    with pytest.raises(ValidationError):
        TutorResponseOutput(
            answer="Valid length response answer text.",
            is_abstention=False,
            confidence_score=1.5,
            citations=[],
        )

    with pytest.raises(ValidationError):
        TutorResponseOutput(
            answer="Valid length response answer text.",
            is_abstention=False,
            confidence_score=-0.1,
            citations=[],
        )

