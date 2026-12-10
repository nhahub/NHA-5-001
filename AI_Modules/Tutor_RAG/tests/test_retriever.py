"""
Unit tests for CourseRetriever.
Owner: Member 2 (Content and RAG Engineer)
"""

from uuid import UUID

from AI_Modules.Tutor_RAG.retriever import CourseRetriever, stem_token, tokenize


def test_tokenize():
    tokens = tokenize("What is a Python function? Explain it.")
    assert "python" in tokens
    assert "function" in tokens
    assert "explain" in tokens
    assert "?" not in tokens
    assert "." not in tokens


def test_stem_token():
    assert stem_token("functions") == "function"
    assert stem_token("running") == "run"
    assert stem_token("processes") == "process"


def test_unicode_and_contraction_normalization():
    assert tokenize("Ｆunction ﬁle café cafe\u0301 don't don’t") == [
        "function", "file", "café", "café", "don't", "don't"
    ]
    assert stem_token("status") == "status"
    assert stem_token("analysis") == "analysis"
    assert stem_token("consensus") == "consensus"


def test_stopwords_do_not_retrieve(db_session, seeded_courses):
    assert CourseRetriever().retrieve_chunks(
        db_session, UUID(seeded_courses["course_a"].id), "what is it don't"
    ) == []


def test_foreign_lesson_cannot_boost_scores(db_session, seeded_courses):
    lesson = seeded_courses["lesson_a"]
    lesson.source_chunk_ids = [seeded_courses["chunk_b1"].id]
    db_session.flush()
    retriever = CourseRetriever()
    args = dict(session=db_session, course_id=UUID(seeded_courses["course_b"].id), query="alkane")
    generic = retriever.retrieve_chunks(**args)
    foreign = retriever.retrieve_chunks(**args, lesson_id=UUID(lesson.id))
    assert [(r.chunk_id, r.score) for r in foreign] == [(r.chunk_id, r.score) for r in generic]


def test_normalized_query_preserves_source(db_session, seeded_courses):
    chunk = seeded_courses["chunk_a1"]
    chunk.text_content = "A ﬁle stores persistent application data."
    db_session.flush()
    results = CourseRetriever().retrieve_chunks(db_session, UUID(seeded_courses["course_a"].id), "file")
    assert results[0].chunk_id == UUID(chunk.id)
    assert results[0].matched_text_excerpt == chunk.text_content


def test_retriever_in_scope_ranking(db_session, seeded_courses):
    retriever = CourseRetriever()
    course_a = seeded_courses["course_a"]

    # Query about recursion
    results = retriever.retrieve_chunks(
        session=db_session,
        course_id=UUID(course_a.id),
        query="How does recursion work and why is a base case needed?",
        top_k=3,
    )

    assert len(results) > 0
    top = results[0]
    assert top.chunk_id == UUID(seeded_courses["chunk_a3"].id)
    assert top.document_name == "advanced_python.pdf"
    assert top.page_number == 4
    assert "base case" in top.matched_text_excerpt.casefold() or "recursion" in top.matched_text_excerpt.casefold()
    assert top.confidence > 0.40


def test_retriever_course_isolation(db_session, seeded_courses):
    retriever = CourseRetriever()
    course_a = seeded_courses["course_a"]
    course_b = seeded_courses["course_b"]

    # Query Course A for chemistry topics present only in Course B
    results_a = retriever.retrieve_chunks(
        session=db_session,
        course_id=UUID(course_a.id),
        query="What is an alkane and why is methane saturated?",
        top_k=3,
    )
    # Course A has zero chemistry chunks; should return empty list
    assert len(results_a) == 0

    # Query Course B for the same chemistry topic; should retrieve Course B chunks
    results_b = retriever.retrieve_chunks(
        session=db_session,
        course_id=UUID(course_b.id),
        query="What is an alkane and why is methane saturated?",
        top_k=3,
    )
    assert len(results_b) > 0
    assert results_b[0].chunk_id == UUID(seeded_courses["chunk_b1"].id)
    assert results_b[0].document_name == "organic_chem.pdf"


def test_retriever_lesson_context_boost(db_session, seeded_courses):
    retriever = CourseRetriever()
    course_a = seeded_courses["course_a"]
    lesson_a = seeded_courses["lesson_a"]

    # Both chunk_a1 (functions) and chunk_a3 (recursion) mention 'function'
    # Without lesson_id:
    res_generic = retriever.retrieve_chunks(
        session=db_session,
        course_id=UUID(course_a.id),
        query="functions in python",
        top_k=3,
    )
    assert res_generic[0].chunk_id == UUID(seeded_courses["chunk_a1"].id)

    # With lesson_id pointing to recursive functions:
    res_scoped = retriever.retrieve_chunks(
        session=db_session,
        course_id=UUID(course_a.id),
        query="functions in programming",
        lesson_id=UUID(lesson_a.id),
        top_k=3,
    )
    # The lesson-associated chunk should receive score boost
    chunk_ids = [c.chunk_id for c in res_scoped]
    assert UUID(seeded_courses["chunk_a3"].id) in chunk_ids


def test_retriever_empty_course(db_session, seeded_courses):
    retriever = CourseRetriever()
    course_a = seeded_courses["course_a"]

    results = retriever.retrieve_chunks(
        session=db_session,
        course_id=UUID(course_a.id),
        query="quantum entanglement and superstrings",
        top_k=3,
    )
    assert results == []

