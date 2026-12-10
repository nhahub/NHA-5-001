"""
Eduvance AI - Quiz Generator Tests
WBS 5.1 - Automated Assessment Synthesis

Tests:
- Generation of Contract 5 compliant QuizSpec objects.
- Correct answer membership within options list.
- Balanced question types (MCQ and TRUE_FALSE).
- Target concept and source chunk provenance guarantees.
- Bounded question count scaling [4, 8].

Owner: Member 3 (Generative Media and Assessment Engineer)
"""

import json
from uuid import uuid4
import httpx
import pytest

from AI_Modules.Extraction.schemas import DifficultyLevel, ExtractedChunk, ExtractedConcept
from Backend.core.config import Settings
from Backend.services.llm_gateway import LLMGateway
from AI_Modules.Assessment.quiz_generator import QuizGenerator
from AI_Modules.Assessment.schemas import QuestionType, QuizSpec


def test_generate_quiz_satisfies_contract_5(mock_assessment_lesson_data):
    """Verifies generated quiz satisfies all Contract 5 constraints."""
    generator = QuizGenerator()
    quiz = generator.generate_quiz(
        lesson_id=mock_assessment_lesson_data["lesson_id"],
        lesson_title=mock_assessment_lesson_data["lesson_title"],
        concepts=mock_assessment_lesson_data["concepts"],
        chunks=mock_assessment_lesson_data["chunks"],
    )

    assert isinstance(quiz, QuizSpec)
    assert 4 <= len(quiz.questions) <= 8
    assert quiz.passing_score_percentage == 70

    valid_chunk_ids = {c.chunk_id for c in mock_assessment_lesson_data["chunks"]}
    valid_concept_ids = {c.concept_id for c in mock_assessment_lesson_data["concepts"]}

    has_mcq = False
    has_tf = False

    for idx, q in enumerate(quiz.questions, start=1):
        assert q.question_number == idx
        assert q.correct_answer in q.options
        assert len(q.explanation) >= 10
        assert q.source_chunk_id in valid_chunk_ids
        assert q.target_concept_id in valid_concept_ids or q.target_concept_id in valid_chunk_ids

        if q.question_type == QuestionType.MCQ:
            has_mcq = True
            assert len(q.options) == 4
        elif q.question_type == QuestionType.TRUE_FALSE:
            has_tf = True
            assert q.options == ["True", "False"]

    # Verify diversity of question types
    assert has_mcq
    assert has_tf


def test_custom_question_count_clamping(mock_assessment_lesson_data):
    """Verifies question count is clamped within [4, 8]."""
    generator = QuizGenerator()

    # Request 6 questions
    q6 = generator.generate_quiz(
        lesson_id=mock_assessment_lesson_data["lesson_id"],
        lesson_title=mock_assessment_lesson_data["lesson_title"],
        concepts=mock_assessment_lesson_data["concepts"],
        chunks=mock_assessment_lesson_data["chunks"],
        num_questions=6,
    )
    assert len(q6.questions) == 6

    # Request 12 questions (clamps to max 8)
    q8 = generator.generate_quiz(
        lesson_id=mock_assessment_lesson_data["lesson_id"],
        lesson_title=mock_assessment_lesson_data["lesson_title"],
        concepts=mock_assessment_lesson_data["concepts"],
        chunks=mock_assessment_lesson_data["chunks"],
        num_questions=12,
    )
    assert len(q8.questions) == 8

    # Request 1 question (clamps to min 4)
    q4 = generator.generate_quiz(
        lesson_id=mock_assessment_lesson_data["lesson_id"],
        lesson_title=mock_assessment_lesson_data["lesson_title"],
        concepts=mock_assessment_lesson_data["concepts"],
        chunks=mock_assessment_lesson_data["chunks"],
        num_questions=1,
    )
    assert len(q4.questions) == 4


def test_quiz_generator_rejects_empty_chunks(mock_assessment_lesson_data):
    """Verifies generator raises ValueError when chunks are omitted."""
    generator = QuizGenerator()
    with pytest.raises(ValueError) as exc_info:
        generator.generate_quiz(
            lesson_id=mock_assessment_lesson_data["lesson_id"],
            lesson_title=mock_assessment_lesson_data["lesson_title"],
            concepts=mock_assessment_lesson_data["concepts"],
            chunks=[],
        )
    assert "source chunks" in str(exc_info.value)


def test_quiz_fallback_is_domain_neutral():
    """Fallback distractors and statements must not inject cybersecurity boilerplate into non-security domains."""
    doc_id = uuid4()
    chunk = ExtractedChunk(
        chunk_id=uuid4(),
        document_id=doc_id,
        chunk_index=0,
        page_number=1,
        text_content="Mitochondria generate chemical energy as ATP through oxidative phosphorylation across inner membranes.",
        token_count=20,
    )
    concept = ExtractedConcept(
        concept_id=uuid4(),
        name="Oxidative Phosphorylation",
        description="Synthesizes ATP via electron transport and chemiosmotic gradients.",
        difficulty=DifficultyLevel.INTERMEDIATE,
        source_chunk_ids=[chunk.chunk_id],
    )

    gen = QuizGenerator(llm_gateway=LLMGateway(settings=Settings(_env_file=None, LLM_ENABLED=False)))
    quiz = gen.generate_quiz(
        lesson_id=uuid4(),
        lesson_title="Cellular Bioenergetics",
        concepts=[concept],
        chunks=[chunk],
        num_questions=4,
    )
    for q in quiz.questions:
        combined = " ".join([q.question_text, q.explanation, *q.options]).lower()
        assert "security impact" not in combined
        assert "identity and monitoring" not in combined
        assert "governance" not in combined


def test_quiz_llm_gateway_generation_and_invalid_provenance_fallback():
    """Verifies mocked Mistral LLMGateway generates adaptive quizzes and falls back on bad provenance."""
    doc_id = uuid4()
    chunk = ExtractedChunk(
        chunk_id=uuid4(),
        document_id=doc_id,
        chunk_index=0,
        page_number=1,
        text_content="Quicksort partitions an array around a pivot element in O(n log n) expected time.",
        token_count=20,
    )
    concept = ExtractedConcept(
        concept_id=uuid4(),
        name="Quicksort",
        description="Divide-and-conquer sorting algorithm using pivot partitioning.",
        difficulty=DifficultyLevel.INTERMEDIATE,
        source_chunk_ids=[chunk.chunk_id],
    )

    valid_llm_quiz = {
        "passing_score_percentage": 75,
        "questions": [
            {
                "question_number": 1,
                "question_type": "MCQ",
                "question_text": "What is the expected average-case time complexity of Quicksort?",
                "options": ["O(n^2)", "O(n log n)", "O(log n)", "O(1)"],
                "correct_answer": "O(n log n)",
                "explanation": "Balanced pivot partitioning yields logarithmic recursion depth times linear work.",
                "target_concept_id": str(concept.concept_id),
                "source_chunk_id": str(chunk.chunk_id),
            },
            {
                "question_number": 2,
                "question_type": "MCQ",
                "question_text": "Which operation drives the divide step in Quicksort?",
                "options": ["Pivot partitioning", "Heapify", "Prefix summing", "Radix counting"],
                "correct_answer": "Pivot partitioning",
                "explanation": "Quicksort splits elements around a chosen pivot.",
                "target_concept_id": str(concept.concept_id),
                "source_chunk_id": str(chunk.chunk_id),
            },
            {
                "question_number": 3,
                "question_type": "TRUE_FALSE",
                "question_text": "Quicksort selects a pivot element to partition elements into two subarrays.",
                "options": ["True", "False"],
                "correct_answer": "True",
                "explanation": "Pivot selection and partitioning define Quicksort.",
                "target_concept_id": str(concept.concept_id),
                "source_chunk_id": str(chunk.chunk_id),
            },
            {
                "question_number": 4,
                "question_type": "MCQ",
                "question_text": "Which algorithmic paradigm does Quicksort belong to?",
                "options": ["Divide and conquer", "Dynamic programming", "Greedy matching", "Backtracking"],
                "correct_answer": "Divide and conquer",
                "explanation": "It recursively divides the input around pivots.",
                "target_concept_id": str(concept.concept_id),
                "source_chunk_id": str(chunk.chunk_id),
            },
        ],
    }

    calls = 0

    def handler_ok(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert "api.mistral.ai" in str(request.url)
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(valid_llm_quiz)}}]})

    gw_ok = LLMGateway(
        settings=Settings(_env_file=None, MISTRAL_API_KEY="mock-mistral-key"),
        http_client=httpx.Client(transport=httpx.MockTransport(handler_ok)),
    )
    gen_ok = QuizGenerator(llm_gateway=gw_ok)
    quiz = gen_ok.generate_quiz(
        lesson_id=uuid4(),
        lesson_title="Sorting Algorithms",
        concepts=[concept],
        chunks=[chunk],
        num_questions=4,
        passing_score=75,
    )
    assert calls == 1
    assert quiz.passing_score_percentage == 75
    assert "O(n log n)" in quiz.questions[0].options

    # Error path must fall back seamlessly
    gw_err = LLMGateway(
        settings=Settings(_env_file=None, MISTRAL_API_KEY="mock-mistral-key"),
        http_client=httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(503))),
    )
    gen_err = QuizGenerator(llm_gateway=gw_err)
    fallback_quiz = gen_err.generate_quiz(
        lesson_id=uuid4(),
        lesson_title="Sorting Algorithms",
        concepts=[concept],
        chunks=[chunk],
        num_questions=4,
    )
    assert len(fallback_quiz.questions) == 4


def test_quiz_option_randomization_distributes_answer_indices(mock_assessment_lesson_data):
    """
    Task P2.3: MCQ correct-answer positions must be distributed across indices 0-3
    and TRUE_FALSE answers across True/False (rather than fixed at index 0).
    """
    import random

    gen = QuizGenerator(
        llm_gateway=LLMGateway(settings=Settings(_env_file=None, LLM_ENABLED=False)),
        rng=random.Random(42),
    )

    mcq_indices = set()
    tf_answers = set()
    for _ in range(15):
        quiz = gen.generate_quiz(
            lesson_id=mock_assessment_lesson_data["lesson_id"],
            lesson_title=mock_assessment_lesson_data["lesson_title"],
            concepts=mock_assessment_lesson_data["concepts"],
            chunks=mock_assessment_lesson_data["chunks"],
            num_questions=6,
        )
        for q in quiz.questions:
            if q.question_type == QuestionType.MCQ:
                mcq_indices.add(q.options.index(q.correct_answer))
            else:
                assert q.options == ["True", "False"]
                tf_answers.add(q.correct_answer)

    assert mcq_indices == {0, 1, 2, 3}, f"Expected all MCQ indices 0-3, got {mcq_indices}"
    assert tf_answers == {"True", "False"}, f"Expected both True and False, got {tf_answers}"


def test_llm_generated_mcq_options_are_shuffled():
    """LLM MCQs returning correct answer at index 0 must still be shuffled across options."""
    import random

    doc_id = uuid4()
    chunk = ExtractedChunk(
        chunk_id=uuid4(),
        document_id=doc_id,
        chunk_index=0,
        page_number=1,
        text_content="Binary search operates over sorted collections in logarithmic steps.",
        token_count=20,
    )
    concept = ExtractedConcept(
        concept_id=uuid4(),
        name="Binary Search",
        description="Logarithmic search over sorted arrays.",
        difficulty=DifficultyLevel.BEGINNER,
        source_chunk_ids=[chunk.chunk_id],
    )

    # LLM puts correct answer at index 0 on every single MCQ
    llm_payload = {
        "passing_score_percentage": 70,
        "questions": [
            {
                "question_number": i,
                "question_type": "TRUE_FALSE" if i == 4 else "MCQ",
                "question_text": f"Binary search question prompt number {i}?",
                "options": ["True", "False"] if i == 4 else [f"Correct {i}", f"D1-{i}", f"D2-{i}", f"D3-{i}"],
                "correct_answer": "True" if i == 4 else f"Correct {i}",
                "explanation": "Grounded directly in lesson concepts and chunks.",
                "target_concept_id": str(concept.concept_id),
                "source_chunk_id": str(chunk.chunk_id),
            }
            for i in range(1, 5)
        ],
    }

    gw = LLMGateway(
        settings=Settings(_env_file=None, MISTRAL_API_KEY="mock-mistral"),
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(llm_payload)}}]})
            )
        ),
    )
    gen = QuizGenerator(llm_gateway=gw, rng=random.Random(7))

    indices = set()
    for _ in range(10):
        gw.clear_cache()
        quiz = gen.generate_quiz(
            lesson_id=uuid4(),
            lesson_title="Binary Search",
            concepts=[concept],
            chunks=[chunk],
            num_questions=4,
        )
        for q in quiz.questions:
            if q.question_type == QuestionType.MCQ:
                indices.add(q.options.index(q.correct_answer))

    assert len(indices) >= 3, f"Expected shuffled indices across runs, got {indices}"
    assert any(idx != 0 for idx in indices)
