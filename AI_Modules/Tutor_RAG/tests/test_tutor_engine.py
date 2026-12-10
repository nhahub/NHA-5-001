"""
Unit tests for TutorEngine (Grounded Generation & Pedagogical Abstention).
Owner: Member 2 (Content and RAG Engineer)
"""

from uuid import UUID, uuid4
import httpx

from Backend.core.config import Settings
from Backend.services.llm_gateway import LLMGateway
from AI_Modules.Tutor_RAG.schemas import TutorQueryRequest
from AI_Modules.Tutor_RAG.tutor_engine import TutorEngine, build_tutor_llm_generator


def test_tutor_engine_grounded_answer(db_session, seeded_courses):
    engine = TutorEngine()
    course_a = seeded_courses["course_a"]

    request = TutorQueryRequest(
        query="How do I define a function in Python?",
        top_k=2,
    )
    response = engine.answer_query(
        session=db_session,
        course_id=UUID(course_a.id),
        request=request,
    )

    assert response.is_abstention is False
    assert response.abstention_reason is None
    assert response.confidence_score >= 0.35
    assert len(response.citations) >= 1

    first_cit = response.citations[0]
    assert first_cit.document_name == "python_basics.pdf"
    assert first_cit.page_number == 1
    assert "def" in first_cit.matched_text_excerpt.casefold() or "function" in first_cit.matched_text_excerpt.casefold()
    assert "def" in response.answer.casefold() or "function" in response.answer.casefold()


def test_tutor_engine_out_of_scope_abstention(db_session, seeded_courses):
    engine = TutorEngine()
    course_a = seeded_courses["course_a"]

    # Question on organic chemistry or astrophysics asked in a Python course
    request = TutorQueryRequest(
        query="What is the chemical mechanism of alkene hydrogenation?",
        top_k=3,
    )
    response = engine.answer_query(
        session=db_session,
        course_id=UUID(course_a.id),
        request=request,
    )

    assert response.is_abstention is True
    assert response.abstention_reason is not None
    assert response.confidence_score <= 0.30
    assert len(response.citations) == 0
    assert "not covered" in response.answer.casefold()


def test_tutor_engine_nonexistent_topic_abstention(db_session, seeded_courses):
    engine = TutorEngine()
    course_a = seeded_courses["course_a"]

    request = TutorQueryRequest(
        query="What is the capital of ancient Mesopotamia?",
        top_k=3,
    )
    response = engine.answer_query(
        session=db_session,
        course_id=UUID(course_a.id),
        request=request,
    )

    assert response.is_abstention is True
    assert response.confidence_score <= 0.30
    assert response.citations == []


def test_tutor_engine_custom_llm_generator(db_session, seeded_courses):
    def mock_llm(query, chunks):
        return f"AI Generated Answer based on {len(chunks)} chunks for {query}."

    engine = TutorEngine(llm_generator=mock_llm)
    course_a = seeded_courses["course_a"]

    request = TutorQueryRequest(query="What is recursion?")
    response = engine.answer_query(
        session=db_session,
        course_id=UUID(course_a.id),
        request=request,
    )

    assert response.is_abstention is False
    assert "AI Generated Answer based on" in response.answer
    assert len(response.citations) >= 1


def test_tutor_engine_llm_generator_fallback_on_error(db_session, seeded_courses):
    def faulty_llm(query, chunks):
        raise RuntimeError("API timeout")

    engine = TutorEngine(llm_generator=faulty_llm)
    course_a = seeded_courses["course_a"]

    request = TutorQueryRequest(query="What is recursion?")
    response = engine.answer_query(
        session=db_session,
        course_id=UUID(course_a.id),
        request=request,
    )

    # Should gracefully fall back to deterministic synthesis instead of crashing
    assert response.is_abstention is False
    assert len(response.answer) >= 10
    assert len(response.citations) >= 1


def test_tutor_engine_llm_gateway_synthesizes_and_preserves_abstention(db_session, seeded_courses):
    llm_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal llm_calls
        llm_calls += 1
        assert "api.groq.com" in str(request.url)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "Recursion solves a problem by having a function invoke itself on a smaller subproblem until reaching a base case [Page 2]."
                        }
                    }
                ]
            },
        )

    gateway = LLMGateway(
        settings=Settings(_env_file=None, GROQ_INFERENCE_TOKEN="mock-groq-token"),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    engine = TutorEngine(llm_generator=build_tutor_llm_generator(gateway))
    course_a = seeded_courses["course_a"]

    # 1. In-scope query uses LLM synthesis (not raw concatenation)
    in_scope = engine.answer_query(
        session=db_session,
        course_id=UUID(course_a.id),
        request=TutorQueryRequest(query="What is recursion?"),
    )
    assert llm_calls == 1
    assert in_scope.is_abstention is False
    assert not in_scope.answer.startswith("Based on the course materials:")
    assert "base case" in in_scope.answer
    assert len(in_scope.citations) >= 1

    # 2. Out-of-scope query must abstain BEFORE calling LLMGateway
    out_of_scope = engine.answer_query(
        session=db_session,
        course_id=UUID(course_a.id),
        request=TutorQueryRequest(query="What is the chemical mechanism of alkene hydrogenation?"),
    )
    assert llm_calls == 1  # Zero additional HTTP calls on abstention
    assert out_of_scope.is_abstention is True
    assert out_of_scope.confidence_score <= 0.30
    assert out_of_scope.citations == []


def test_tutor_engine_llm_gateway_error_falls_back_cleanly(db_session, seeded_courses):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": "rate_limited"})

    gateway = LLMGateway(
        settings=Settings(_env_file=None, GROQ_INFERENCE_TOKEN="mock-groq-token"),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    engine = TutorEngine(llm_gateway=gateway)
    course_a = seeded_courses["course_a"]

    resp = engine.answer_query(
        session=db_session,
        course_id=UUID(course_a.id),
        request=TutorQueryRequest(query="How do I define a function in Python?"),
    )
    assert resp.is_abstention is False
    assert resp.answer.startswith("Based on the course materials:")
    assert len(resp.citations) >= 1

