"""
Unit tests for ConceptExtractor
WBS 3.2 - Step 4: Concept Extraction & Graph Linking
"""

import json
from uuid import uuid4
import httpx
import pytest

from Backend.core.config import Settings
from Backend.services.llm_gateway import LLMGateway
from AI_Modules.Extraction.schemas import DifficultyLevel, ExtractedChunk
from AI_Modules.Extraction.concept_extractor import ConceptExtractor


def test_concept_extractor_empty_chunks():
    extractor = ConceptExtractor()
    assert extractor.extract_concepts([]) == []


def test_concept_extractor_definitional_patterns():
    doc_id = uuid4()
    chunk1 = ExtractedChunk(
        document_id=doc_id,
        chunk_index=0,
        page_number=1,
        text_content=(
            "Asset Management is defined as the systematic identification, categorization, "
            "and inventory of organizational physical systems, software, and external data feeds."
        ),
        token_count=25,
        section_header="1.0 Core Functions",
    )
    chunk2 = ExtractedChunk(
        document_id=doc_id,
        chunk_index=1,
        page_number=2,
        text_content=(
            "Risk Assessment refers to the quantitative and qualitative evaluation of operational threats, "
            "vulnerabilities, and adverse likelihood across infrastructure components."
        ),
        token_count=26,
        section_header="2.0 Risk Analysis",
    )

    extractor = ConceptExtractor()
    concepts = extractor.extract_concepts([chunk1, chunk2])

    assert len(concepts) >= 2
    concept_names = [c.name for c in concepts]
    assert "Asset Management" in concept_names
    assert "Risk Assessment" in concept_names

    # Check descriptions
    for c in concepts:
        assert len(c.description) >= 10
        assert len(c.source_chunk_ids) > 0

    # Document position alone does not establish a prerequisite
    risk_concept = next(c for c in concepts if c.name == "Risk Assessment")
    assert risk_concept.prerequisite_names == []


def test_concept_extractor_section_header_concept():
    doc_id = uuid4()
    chunk = ExtractedChunk(
        document_id=doc_id,
        chunk_index=0,
        page_number=1,
        text_content=(
            "Organizations must establish formal boundary access control policies. "
            "Network perimeters require continuous monitoring and zero-trust authentication."
        ),
        token_count=22,
        section_header="Access Control",
    )

    extractor = ConceptExtractor()
    concepts = extractor.extract_concepts([chunk])

    assert len(concepts) >= 1
    assert any(c.name == "Access Control" for c in concepts)
    ac_concept = next(c for c in concepts if c.name == "Access Control")
    assert chunk.chunk_id in ac_concept.source_chunk_ids


def test_concept_extractor_difficulty_grading():
    doc_id = uuid4()
    chunk_intro = ExtractedChunk(
        document_id=doc_id,
        chunk_index=0,
        page_number=1,
        text_content="Introduction to cybersecurity fundamentals and overview of basic security hygiene principles.",
        token_count=15,
        section_header="Basic Fundamentals",
    )
    chunk_adv = ExtractedChunk(
        document_id=doc_id,
        chunk_index=9,
        page_number=10,
        text_content="Continuous adaptive risk governance and regulatory audit compliance metrics for Tier 4 enterprises.",
        token_count=18,
        section_header="Adaptive Governance",
    )

    extractor = ConceptExtractor()
    concepts = extractor.extract_concepts([chunk_intro, chunk_adv])

    intro_concept = next((c for c in concepts if "Fundamental" in c.name or "Basic" in c.name), None)
    adv_concept = next((c for c in concepts if "Governance" in c.name or "Adaptive" in c.name), None)

    if intro_concept:
        assert intro_concept.difficulty == DifficultyLevel.BEGINNER
    if adv_concept:
        assert adv_concept.difficulty == DifficultyLevel.ADVANCED


def test_domain_neutral_fallback_non_security_content():
    doc_id = uuid4()
    c1 = ExtractedChunk(
        document_id=doc_id,
        chunk_index=0,
        page_number=1,
        text_content=(
            "Cellular Respiration is defined as the metabolic pathway converting biochemical energy "
            "from nutrients into adenosine triphosphate across eukaryotic mitochondria."
        ),
        token_count=22,
        section_header="Biology Fundamentals",
    )
    c2 = ExtractedChunk(
        document_id=doc_id,
        chunk_index=1,
        page_number=2,
        text_content=(
            "Calvin Cycle involves light-independent carbon fixation reactions inside plant chloroplasts "
            "using ATP and NADPH from earlier photosynthetic stages."
        ),
        token_count=20,
        section_header="Carbon Fixation",
    )

    extractor = ConceptExtractor(
        llm_gateway=LLMGateway(settings=Settings(_env_file=None, LLM_ENABLED=False))
    )
    concepts = extractor.extract_concepts([c1, c2])
    assert any(c.name == "Cellular Respiration" for c in concepts)
    assert any(c.name == "Calvin Cycle" for c in concepts)
    for concept in concepts:
        assert "cybersecurity" not in concept.description.lower()


def test_llm_batched_extraction_filters_invalid_chunks_and_breaks_cycles():
    doc_id = uuid4()
    chunk1 = ExtractedChunk(
        document_id=doc_id,
        chunk_index=0,
        page_number=1,
        text_content="Linear Regression models the linear relationship between scalar input features and continuous targets.",
        token_count=16,
        section_header="Linear Models",
    )
    chunk2 = ExtractedChunk(
        document_id=doc_id,
        chunk_index=1,
        page_number=2,
        text_content="Gradient Descent iteratively minimizes differentiable loss functions. Gradient Descent builds on Linear Regression.",
        token_count=16,
        section_header="Optimization",
    )
    chunk3 = ExtractedChunk(
        document_id=doc_id,
        chunk_index=2,
        page_number=3,
        text_content="Backpropagation computes parameter gradients through computational graphs using chain rule differentiation.",
        token_count=16,
        section_header="Neural Training",
    )

    batch_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal batch_calls
        batch_calls += 1
        if batch_calls == 1:
            payload = {
                "concepts": [
                    {
                        "name": "Linear Regression",
                        "description": "Models linear relationships between predictors and continuous target values.",
                        "difficulty": "BEGINNER",
                        "prerequisite_names": ["Gradient Descent"],  # Mutual cycle candidate with batch 1 item 2
                        "source_chunk_ids": [str(chunk1.chunk_id), "00000000-0000-0000-0000-000000000000"],
                    },
                    {
                        "name": "Gradient Descent",
                        "description": "First-order iterative optimization algorithm for minimizing loss functions.",
                        "difficulty": "INTERMEDIATE",
                        "prerequisite_names": ["Linear Regression"],
                        "source_chunk_ids": [str(chunk2.chunk_id)],
                    },
                ]
            }
        else:
            payload = {
                "concepts": [
                    {
                        "name": "Backpropagation",
                        "description": "Computes multi-layer neural network gradients via reverse-mode differentiation.",
                        "difficulty": "ADVANCED",
                        "prerequisite_names": ["Gradient Descent", "Nonexistent Topic"],
                        "source_chunk_ids": [str(chunk3.chunk_id)],
                    }
                ]
            }
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}]},
        )

    gateway = LLMGateway(
        settings=Settings(_env_file=None, GEMINI_API_KEY="mock-gemini-key"),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    extractor = ConceptExtractor(llm_gateway=gateway, batch_size=2)
    concepts = extractor.extract_concepts([chunk1, chunk2, chunk3])

    assert batch_calls == 2
    by_name = {c.name: c for c in concepts}
    assert set(by_name.keys()) == {"Linear Regression", "Gradient Descent", "Backpropagation"}

    # Fake chunk UUID must be stripped, leaving only genuine chunk1.chunk_id
    assert by_name["Linear Regression"].source_chunk_ids == [chunk1.chunk_id]

    # Mutual cycle between Linear Regression and Gradient Descent must be broken
    assert not (
        "Gradient Descent" in by_name["Linear Regression"].prerequisite_names
        and "Linear Regression" in by_name["Gradient Descent"].prerequisite_names
    )
    # Cross-batch valid prerequisite preserved; unknown prerequisite dropped
    assert by_name["Backpropagation"].prerequisite_names == ["Gradient Descent"]


def test_llm_extraction_error_falls_back_to_regex():
    doc_id = uuid4()
    chunk = ExtractedChunk(
        document_id=doc_id,
        chunk_index=0,
        page_number=1,
        text_content=(
            "Supply and Demand is defined as the economic relationship balancing market quantity "
            "and equilibrium price under competitive allocation."
        ),
        token_count=20,
        section_header="Market Equilibrium",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "service unavailable"})

    gateway = LLMGateway(
        settings=Settings(_env_file=None, GEMINI_API_KEY="mock-gemini-key"),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    extractor = ConceptExtractor(llm_gateway=gateway)
    concepts = extractor.extract_concepts([chunk])

    assert any(c.name == "Supply and Demand" for c in concepts)
    assert all(chunk.chunk_id in c.source_chunk_ids for c in concepts)


def test_supplemental_source_topics_preserve_later_pages_without_invented_dependencies():
    from uuid import uuid4
    from AI_Modules.Extraction.schemas import ExtractedChunk
    chunks = [ExtractedChunk(document_id=uuid4(), chunk_index=i, page_number=i+1,
                             text_content=f"Practical source passage number {i} explains a distinct application.", token_count=12)
              for i in range(5)]
    concepts = ConceptExtractor._complete_source_coverage(chunks, [])
    assert {cid for c in concepts for cid in c.source_chunk_ids} == {c.chunk_id for c in chunks}
    assert all(not c.prerequisite_names for c in concepts)
    assert [c.description for c in concepts] == [c.text_content for c in chunks]
