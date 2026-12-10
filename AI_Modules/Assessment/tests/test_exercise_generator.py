"""
Eduvance AI - Practical Exercise Generator Tests
WBS 5.1 - Hands-on Challenge & Rubric Synthesis

Tests:
- Generation of Contract 5 compliant PracticalExerciseSpec objects.
- Realistic problem prompts aligned with lesson concepts.
- Starter code template synthesis.
- Multi-criteria rubric formulation (summing to 100 points).

Owner: Member 3 (Generative Media and Assessment Engineer)
"""

import json
from uuid import uuid4
import httpx

from AI_Modules.Extraction.schemas import DifficultyLevel, ExtractedChunk, ExtractedConcept
from Backend.core.config import Settings
from Backend.services.llm_gateway import LLMGateway
from AI_Modules.Assessment.exercise_generator import PracticalExerciseGenerator
from AI_Modules.Assessment.schemas import PracticalExerciseSpec


def test_generate_practical_exercise_satisfies_contract_5(mock_assessment_lesson_data):
    """Verifies generated exercise meets Contract 5 criteria and rubric point conventions."""
    generator = PracticalExerciseGenerator()
    exercise = generator.generate_exercise(
        lesson_id=mock_assessment_lesson_data["lesson_id"],
        lesson_title=mock_assessment_lesson_data["lesson_title"],
        learning_objectives=mock_assessment_lesson_data["learning_objectives"],
        concepts=mock_assessment_lesson_data["concepts"],
        chunks=mock_assessment_lesson_data["chunks"],
    )

    assert isinstance(exercise, PracticalExerciseSpec)
    assert len(exercise.prompt) >= 20
    assert len(exercise.deliverable_description) >= 15
    assert exercise.starter_template is not None
    assert "def " in exercise.starter_template
    assert len(exercise.rubric_criteria) >= 2

    # Check total points sum to 100
    total_points = sum(c.points for c in exercise.rubric_criteria)
    assert total_points == 100

    # Check alignment with target concepts
    top_concept_name = mock_assessment_lesson_data["concepts"][0].name
    assert top_concept_name in exercise.prompt or top_concept_name in exercise.starter_template


def test_exercise_fallback_is_domain_neutral():
    doc_id = uuid4()
    chunk = ExtractedChunk(
        chunk_id=uuid4(),
        document_id=doc_id,
        chunk_index=0,
        page_number=1,
        text_content="Merge sort divides arrays recursively and merges sorted halves stably.",
        token_count=20,
    )
    concept = ExtractedConcept(
        concept_id=uuid4(),
        name="Merge Sort",
        description="Recursive stable sorting in O(n log n) time.",
        difficulty=DifficultyLevel.INTERMEDIATE,
        source_chunk_ids=[chunk.chunk_id],
    )

    gen = PracticalExerciseGenerator(llm_gateway=LLMGateway(settings=Settings(_env_file=None, LLM_ENABLED=False)))
    exercise = gen.generate_exercise(
        lesson_id=uuid4(),
        lesson_title="Divide and Conquer Sorting",
        learning_objectives=["Implement stable merge sorting"],
        concepts=[concept],
        chunks=[chunk],
    )
    assert "audit_logging_enabled" not in (exercise.starter_template or "")
    assert "identity, resource access" not in (exercise.starter_template or "")
    assert sum(c.points for c in exercise.rubric_criteria) == 100


def test_exercise_llm_gateway_success_and_rubric_validation_fallback():
    doc_id = uuid4()
    chunk = ExtractedChunk(
        chunk_id=uuid4(),
        document_id=doc_id,
        chunk_index=0,
        page_number=1,
        text_content="Binary Search finds an item in a sorted array in logarithmic time.",
        token_count=20,
    )
    concept = ExtractedConcept(
        concept_id=uuid4(),
        name="Binary Search",
        description="Logarithmic search algorithm over sorted arrays.",
        difficulty=DifficultyLevel.BEGINNER,
        source_chunk_ids=[chunk.chunk_id],
    )

    llm_exercise = {
        "prompt": "Implement iterative and recursive binary search routines handling empty arrays and boundary indices.",
        "deliverable_description": "A Python module with binary_search(arr, target) and unit test cases.",
        "starter_template": "def binary_search(arr: list[int], target: int) -> int:\n    return -1\n",
        "rubric_criteria": [
            {"criterion": "Correctness & Bounds", "points": 60, "description": "Finds targets and handles missing items cleanly."},
            {"criterion": "Complexity & Style", "points": 40, "description": "Maintains O(log n) loop invariants and clear docstrings."},
        ],
    }

    gw_ok = LLMGateway(
        settings=Settings(_env_file=None, MISTRAL_API_KEY="mock-mistral-key"),
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(llm_exercise)}}]})
            )
        ),
    )
    gen = PracticalExerciseGenerator(llm_gateway=gw_ok)
    spec = gen.generate_exercise(
        lesson_id=uuid4(),
        lesson_title="Searching Algorithms",
        learning_objectives=["Implement O(log n) search"],
        concepts=[concept],
        chunks=[chunk],
    )
    assert "def binary_search" in (spec.starter_template or "")
    assert sum(c.points for c in spec.rubric_criteria) == 100

    # Invalid rubric sum (!= 100) falls back deterministically to 100-point fallback
    bad_exercise = {**llm_exercise, "rubric_criteria": [{"criterion": "A", "points": 30, "description": "Not summing to 100 points."}, {"criterion": "B", "points": 20, "description": "Also insufficient sum total."}]}
    gw_bad = LLMGateway(
        settings=Settings(_env_file=None, MISTRAL_API_KEY="mock-mistral-key"),
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(bad_exercise)}}]})
            )
        ),
    )
    gen_bad = PracticalExerciseGenerator(llm_gateway=gw_bad)
    fallback_spec = gen_bad.generate_exercise(
        lesson_id=uuid4(),
        lesson_title="Searching Algorithms",
        learning_objectives=["Implement O(log n) search"],
        concepts=[concept],
        chunks=[chunk],
    )
    assert sum(c.points for c in fallback_spec.rubric_criteria) == 100
