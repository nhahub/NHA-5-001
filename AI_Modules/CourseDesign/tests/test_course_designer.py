"""
Eduvance AI - Course Designer Engine Tests
WBS 3.3 - Course Curriculum & Syllabus Synthesis

Tests:
- Deterministic curriculum generation from Contract 1 extraction output.
- Pedagogical sequencing (prerequisites and beginner concepts ordered first).
- Bloom's taxonomy learning objectives formulation.
- Source chunk and target concept provenance guarantees.
- Bounded curriculum scaling (small vs large concept sets).
- LLM prompt generation and resilient JSON parsing fallback.

Owner: Member 2 (Content and RAG Engineer)
"""

import json
from uuid import uuid4
import httpx
import pytest

from Backend.core.config import Settings
from Backend.services.llm_gateway import LLMGateway
from AI_Modules.CourseDesign.course_designer import CourseDesigner
from AI_Modules.CourseDesign.schemas import CourseDesignOutput
from AI_Modules.Extraction.schemas import (
    ContentExtractionOutput,
    DifficultyLevel,
    ExtractedChunk,
    ExtractedConcept,
)


def test_generate_curriculum_produces_contract_2_valid_output(mock_extraction_output: ContentExtractionOutput):
    """Verifies that generated curriculum strictly satisfies all Contract 2 Pydantic constraints."""
    designer = CourseDesigner()
    result = designer.generate_curriculum(mock_extraction_output)

    assert isinstance(result, CourseDesignOutput)
    assert len(result.course_title) >= 5
    assert len(result.description) >= 20

    # Flexible curriculum: at least 1 module and 1 lesson per module
    assert len(result.modules) >= 1

    for mod in result.modules:
        assert len(mod.lessons) >= 1
        assert len(mod.title) >= 2
        assert len(mod.description) >= 5

        # Verify lesson sequence indices are sequential starting at 1
        for idx, lesson in enumerate(mod.lessons, start=1):
            assert lesson.lesson_sequence == idx
            assert 5 <= lesson.estimated_minutes <= 30
            assert len(lesson.learning_objectives) >= 2
            assert len(lesson.target_concept_ids) >= 1
            assert len(lesson.source_chunk_ids) >= 1


def test_pedagogical_concept_sequencing(mock_extraction_output: ContentExtractionOutput):
    """Verifies beginner and prerequisite concepts are scheduled in earlier modules."""
    designer = CourseDesigner()
    result = designer.generate_curriculum(mock_extraction_output)

    concept_lookup = {c.concept_id: c for c in mock_extraction_output.concepts}

    # Inspect Module 1 lessons
    mod1_concept_ids = []
    for lesson in result.modules[0].lessons:
        mod1_concept_ids.extend(lesson.target_concept_ids)

    mod1_concepts = [concept_lookup[cid] for cid in mod1_concept_ids]

    # First module must prioritize BEGINNER or zero-prerequisite concepts
    assert any(c.difficulty == DifficultyLevel.BEGINNER for c in mod1_concepts)
    assert any(len(c.prerequisite_names) == 0 for c in mod1_concepts)

    # Last module should host ADVANCED concepts
    last_mod_concept_ids = []
    for lesson in result.modules[-1].lessons:
        last_mod_concept_ids.extend(lesson.target_concept_ids)

    last_mod_concepts = [concept_lookup[cid] for cid in last_mod_concept_ids]
    assert any(c.difficulty == DifficultyLevel.ADVANCED for c in last_mod_concepts)


def test_learning_objectives_bloom_taxonomy(mock_extraction_output: ContentExtractionOutput):
    """Verifies that all learning objectives are phrased using Bloom's taxonomy action verbs."""
    designer = CourseDesigner()
    result = designer.generate_curriculum(mock_extraction_output)

    recognized_bloom_roots = {
        "identify", "define", "explain", "describe", "recognize", "summarize",
        "differentiate", "clarify", "apply", "implement", "analyze", "execute",
        "construct", "examine", "integrate", "demonstrate", "evaluate", "optimize",
        "formulate", "design", "assess", "synthesize", "standardize", "govern",
    }

    for mod in result.modules:
        for lesson in mod.lessons:
            assert len(lesson.learning_objectives) >= 2
            for obj in lesson.learning_objectives:
                first_word = obj.split()[0].lower()
                assert first_word in recognized_bloom_roots, (
                    f"Objective '{obj}' does not start with a recognized Bloom's taxonomy action verb."
                )


def test_citation_provenance_preservation(mock_extraction_output: ContentExtractionOutput):
    """Verifies that 100% of target concepts and source chunks in lessons link to original inputs."""
    designer = CourseDesigner()
    result = designer.generate_curriculum(mock_extraction_output)

    valid_concept_ids = {c.concept_id for c in mock_extraction_output.concepts}
    valid_chunk_ids = {c.chunk_id for c in mock_extraction_output.chunks}

    for mod in result.modules:
        for lesson in mod.lessons:
            for cid in lesson.target_concept_ids:
                assert cid in valid_concept_ids, f"Concept ID {cid} is not in source extraction concepts."
            for chid in lesson.source_chunk_ids:
                assert chid in valid_chunk_ids, f"Chunk ID {chid} is not in source extraction chunks."


def test_minimal_concepts_scaling():
    """Verifies curriculum generator handles small concept sets while honoring Contract 2 bounds [2, 4]."""
    course_id = uuid4()
    doc_id = uuid4()

    chunks = [
        ExtractedChunk(
            chunk_id=uuid4(),
            document_id=doc_id,
            chunk_index=0,
            page_number=1,
            text_content="Basic computing principles include binary logic, registers, and execution cycles.",
            token_count=100,
        ),
        ExtractedChunk(
            chunk_id=uuid4(),
            document_id=doc_id,
            chunk_index=1,
            page_number=2,
            text_content="Memory hierarchy manages caching, RAM access, and long-term persistent storage.",
            token_count=110,
        ),
    ]

    concepts = [
        ExtractedConcept(
            concept_id=uuid4(),
            name="Binary Logic",
            description="Foundation of digital computing and electronic switching.",
            difficulty=DifficultyLevel.BEGINNER,
            prerequisite_names=[],
            source_chunk_ids=[chunks[0].chunk_id],
        ),
        ExtractedConcept(
            concept_id=uuid4(),
            name="Memory Hierarchy",
            description="Structured architecture from CPU caches to persistent storage.",
            difficulty=DifficultyLevel.INTERMEDIATE,
            prerequisite_names=["Binary Logic"],
            source_chunk_ids=[chunks[1].chunk_id],
        ),
    ]

    minimal_output = ContentExtractionOutput(
        course_id=course_id,
        chunks=chunks,
        concepts=concepts,
    )

    designer = CourseDesigner()
    result = designer.generate_curriculum(minimal_output)

    # Minimal concept sets now naturally scale to 1 module without forced splitting
    assert len(result.modules) == 1
    for mod in result.modules:
        assert len(mod.lessons) >= 1
        for lesson in mod.lessons:
            assert len(lesson.learning_objectives) >= 2


def test_flexible_curriculum_exceeds_legacy_module_and_lesson_caps():
    """Verifies generated and LLM-parsed curricula support 1 module, >4 modules, and >3 lessons/module."""
    course_id = uuid4()
    doc_id = uuid4()
    chunks = [
        ExtractedChunk(
            chunk_id=uuid4(),
            document_id=doc_id,
            chunk_index=i,
            page_number=i + 1,
            text_content=f"Detailed module topic {i + 1} covering structured systems engineering foundations.",
            token_count=90,
        )
        for i in range(10)
    ]
    concepts = [
        ExtractedConcept(
            concept_id=uuid4(),
            name=f"Topic Concept {i + 1}",
            description=f"Concept {i + 1} explaining domain practice {i + 1}.",
            difficulty=DifficultyLevel.BEGINNER if i < 3 else DifficultyLevel.INTERMEDIATE,
            prerequisite_names=[f"Topic Concept {i}"] if i > 0 else [],
            source_chunk_ids=[chunks[i].chunk_id],
        )
        for i in range(10)
    ]
    extraction = ContentExtractionOutput(course_id=course_id, chunks=chunks, concepts=concepts)

    # 10 concepts naturally produce > 4 modules (5 modules) without fixed cap
    designer = CourseDesigner()
    multi_mod = designer.generate_curriculum(extraction)
    assert len(multi_mod.modules) > 4

    # Explicit single-module sizing puts > 3 lessons inside one module cleanly
    single_mod_designer = CourseDesigner(max_modules=1)
    single_mod = single_mod_designer.generate_curriculum(extraction)
    assert len(single_mod.modules) == 1
    assert len(single_mod.modules[0].lessons) > 3

    # LLM output with 5 modules and 4 lessons in module 1 validates cleanly
    payload = {
        "course_title": "Expanded Cloud Architecture Curriculum",
        "description": "Flexible multi-module course structure exceeding former 4-module and 3-lesson limits.",
        "modules": [
            {
                "module_sequence": 1,
                "title": "Module 1: Core Foundations",
                "description": "Broad foundational module containing four focused lessons.",
                "lessons": [
                    {
                        "lesson_sequence": li + 1,
                        "title": f"Foundation Lesson {li + 1}",
                        "estimated_minutes": 10,
                        "learning_objectives": ["Identify foundational pattern", "Explain design trade-off"],
                        "target_concept_ids": [str(concepts[li].concept_id)],
                        "source_chunk_ids": [str(chunks[li].chunk_id)],
                    }
                    for li in range(4)
                ],
            },
        ]
        + [
            {
                "module_sequence": mi + 2,
                "title": f"Module {mi + 2}: Applied Topic {mi + 2}",
                "description": f"Applied concepts for module {mi + 2}.",
                "lessons": [
                    {
                        "lesson_sequence": 1,
                        "title": f"Applied Lesson {mi + 2}",
                        "estimated_minutes": 10,
                        "learning_objectives": ["Apply concept practice", "Evaluate system behavior"],
                        "target_concept_ids": [str(concepts[mi + 4].concept_id)],
                        "source_chunk_ids": [str(chunks[mi + 4].chunk_id)],
                    }
                ],
            }
            for mi in range(4)
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}]},
        )

    gateway = LLMGateway(
        settings=Settings(_env_file=None, GEMINI_API_KEY="mock-gemini-key"),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    llm_result = CourseDesigner(llm_gateway=gateway).generate_curriculum(extraction)
    assert len(llm_result.modules) == 5
    assert len(llm_result.modules[0].lessons) == 4


def test_llm_prompt_generation_and_fallback_parsing(mock_extraction_output: ContentExtractionOutput):
    """Verifies LLM prompt construction and resilient parsing fallback mechanism."""
    designer = CourseDesigner()

    # 1. Prompt generation
    prompt_dict = designer.generate_llm_prompt(mock_extraction_output)
    assert "system_instruction" in prompt_dict
    assert "user_prompt" in prompt_dict
    assert "Contract 2" in prompt_dict["system_instruction"]
    assert "2 to 4 modules" not in prompt_dict["system_instruction"]
    assert "1 to 3 lessons" not in prompt_dict["system_instruction"]
    assert str(mock_extraction_output.course_id) in prompt_dict["user_prompt"]

    # 2. Resilient parsing on malformed LLM response -> falls back to deterministic generation
    malformed_response = "Here is the course outline: ```json { invalid_json ... ```"
    fallback_result = designer.parse_llm_response(malformed_response, mock_extraction_output)
    assert isinstance(fallback_result, CourseDesignOutput)
    assert len(fallback_result.modules) >= 1


def test_llm_gateway_curriculum_generation_success(mock_extraction_output: ContentExtractionOutput):
    """Verifies CourseDesigner wires generate_llm_prompt to LLMGateway structured_json profile."""
    c_ids = [str(c.concept_id) for c in mock_extraction_output.concepts]
    ch_ids = [str(c.chunk_id) for c in mock_extraction_output.chunks]

    llm_curriculum = {
        "course_title": "LLM Designed Enterprise Security Curriculum",
        "description": "Structured multi-module course designed directly from extracted source concepts and evidence.",
        "modules": [
            {
                "module_sequence": 1,
                "title": "Module 1: Security Foundations",
                "description": "Foundational governance and asset tracking controls.",
                "lessons": [
                    {
                        "lesson_sequence": 1,
                        "title": "Governance and Asset Inventory",
                        "estimated_minutes": 12,
                        "learning_objectives": [
                            "Identify core governance responsibilities across teams",
                            "Explain asset inventory tracking prior to access control",
                        ],
                        "target_concept_ids": [c_ids[0], c_ids[1]],
                        "source_chunk_ids": [ch_ids[0], ch_ids[1]],
                    }
                ],
            },
            {
                "module_sequence": 2,
                "title": "Module 2: Risk and Operations",
                "description": "Applying threat analysis and monitoring workflows.",
                "lessons": [
                    {
                        "lesson_sequence": 1,
                        "title": "Risk Analysis and Threat Operations",
                        "estimated_minutes": 15,
                        "learning_objectives": [
                            "Apply structured risk assessment criteria",
                            "Analyze continuous threat telemetry indicators",
                        ],
                        "target_concept_ids": [c_ids[2], c_ids[3], c_ids[4], c_ids[5]],
                        "source_chunk_ids": [ch_ids[2], ch_ids[3]],
                    }
                ],
            },
        ],
    }

    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": json.dumps(llm_curriculum)}]}}]},
        )

    gateway = LLMGateway(
        settings=Settings(_env_file=None, GEMINI_API_KEY="mock-gemini-key"),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    designer = CourseDesigner(llm_gateway=gateway)
    result = designer.generate_curriculum(mock_extraction_output)

    assert calls == 1
    assert result.course_title == "LLM Designed Enterprise Security Curriculum"
    assert len(result.modules) == 2


def test_llm_gateway_ungrounded_uuids_or_error_falls_back(mock_extraction_output: ContentExtractionOutput):
    """If LLM returns unknown UUIDs or fails HTTP calls, falls back to deterministic curriculum."""
    bad_curriculum = {
        "course_title": "Hallucinated Course Title",
        "description": "Contains unknown concept UUIDs that must fail provenance check.",
        "modules": [
            {
                "module_sequence": 1,
                "title": "Module 1",
                "description": "Invalid provenance test.",
                "lessons": [
                    {
                        "lesson_sequence": 1,
                        "title": "Fake Lesson",
                        "estimated_minutes": 10,
                        "learning_objectives": ["Identify topic one", "Explain topic two"],
                        "target_concept_ids": [str(uuid4())],
                        "source_chunk_ids": [str(mock_extraction_output.chunks[0].chunk_id)],
                    }
                ],
            },
            {
                "module_sequence": 2,
                "title": "Module 2",
                "description": "Second module for bounds.",
                "lessons": [
                    {
                        "lesson_sequence": 1,
                        "title": "Another Lesson",
                        "estimated_minutes": 10,
                        "learning_objectives": ["Apply concept A", "Evaluate concept B"],
                        "target_concept_ids": [str(mock_extraction_output.concepts[0].concept_id)],
                        "source_chunk_ids": [str(mock_extraction_output.chunks[0].chunk_id)],
                    }
                ],
            },
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": json.dumps(bad_curriculum)}]}}]},
        )

    gateway = LLMGateway(
        settings=Settings(_env_file=None, GEMINI_API_KEY="mock-gemini-key"),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    designer = CourseDesigner(llm_gateway=gateway)
    result = designer.generate_curriculum(mock_extraction_output)

    # Fallback succeeded with genuine concept provenance
    valid_concept_ids = {c.concept_id for c in mock_extraction_output.concepts}
    assert result.course_title != "Hallucinated Course Title"
    for mod in result.modules:
        for les in mod.lessons:
            assert set(les.target_concept_ids).issubset(valid_concept_ids)


def test_cyclic_prerequisites_rejected_before_llm_call():
    """Cyclic prerequisites must fail deterministically upfront even when LLM is enabled."""
    doc_id = uuid4()
    chunk = ExtractedChunk(
        chunk_id=uuid4(),
        document_id=doc_id,
        chunk_index=0,
        page_number=1,
        text_content="Cycle test content discussing Concept A and Concept B prerequisites explicitly.",
        token_count=20,
    )
    concepts = [
        ExtractedConcept(
            concept_id=uuid4(),
            name="Concept A",
            description="First cyclic node for cycle check.",
            difficulty=DifficultyLevel.BEGINNER,
            prerequisite_names=["Concept B"],
            source_chunk_ids=[chunk.chunk_id],
        ),
        ExtractedConcept(
            concept_id=uuid4(),
            name="Concept B",
            description="Second cyclic node for cycle check.",
            difficulty=DifficultyLevel.BEGINNER,
            prerequisite_names=["Concept A"],
            source_chunk_ids=[chunk.chunk_id],
        ),
    ]
    extraction = ContentExtractionOutput(course_id=uuid4(), chunks=[chunk], concepts=concepts)

    def fail_if_called(request: httpx.Request) -> httpx.Response:
        raise AssertionError("LLM should not be called for cyclic prerequisite input")

    gateway = LLMGateway(
        settings=Settings(_env_file=None, GEMINI_API_KEY="mock-gemini-key"),
        http_client=httpx.Client(transport=httpx.MockTransport(fail_if_called)),
    )
    designer = CourseDesigner(llm_gateway=gateway)
    with pytest.raises(ValueError, match="Cyclic prerequisites"):
        designer.generate_curriculum(extraction)
