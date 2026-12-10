"""
Eduvance AI - Course Design Data Contracts
WBS 3.3 - Course Designer Agent Schemas

Defines Pydantic v2 validation models strictly adhering to:
- Contract 2 (Course Designer Agent) from WBS 2.1 (Architecture & Contracts)
- Database entity representations (Database/models/all_models.py: Module, Lesson)

Owner: Member 2 (Content and RAG Engineer)
"""

from typing import Dict, List, Literal, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from Backend.core.persistence_contracts import ReviewFindingContract


class LessonDesign(BaseModel):
    """
    Structured lesson unit within a course module.
    Directly conforms to WBS 2.1 Contract 2 (CourseDesignOutput.modules[].lessons[]).
    """
    model_config = ConfigDict(from_attributes=True)

    id: Optional[UUID] = Field(default=None, description="Persistent unique identifier of the lesson entity")
    lesson_sequence: int = Field(
        ge=1,
        description="1-indexed sequence order of the lesson within its parent module",
    )
    title: str = Field(
        min_length=2,
        max_length=255,
        description="Pedagogically descriptive lesson title",
    )
    estimated_minutes: int = Field(
        ge=5,
        le=30,
        default=10,
        description="Estimated completion time in minutes (constrained to 5-30 minutes)",
    )
    learning_objectives: List[str] = Field(
        min_length=2,
        description="At least 2 measurable learning objectives phrased using Bloom's taxonomy action verbs",
    )
    target_concept_ids: List[UUID] = Field(
        min_length=1,
        description="UUID references to domain concepts taught and reinforced in this lesson",
    )
    source_chunk_ids: List[UUID] = Field(
        min_length=1,
        description="UUID references to source document chunks providing grounding evidence for this lesson",
    )


class ModuleDesign(BaseModel):
    """
    High-level thematic course module grouping related lessons.
    Directly conforms to WBS 2.1 Contract 2 (CourseDesignOutput.modules[]).
    """
    model_config = ConfigDict(from_attributes=True)

    id: Optional[UUID] = Field(default=None, description="Persistent unique identifier of the module entity")
    module_sequence: int = Field(
        ge=1,
        description="1-indexed sequence order of the module within the course",
    )
    title: str = Field(
        min_length=2,
        max_length=255,
        description="Thematic module title",
    )
    description: str = Field(
        min_length=5,
        description="Overview of topics and competencies covered within this module",
    )
    lessons: List[LessonDesign] = Field(
        min_length=1,
        description="Structured lessons contained within this module (at least 1 lesson)",
    )


class CourseDesignOutput(BaseModel):
    """
    Root contract output produced by the Course Designer Agent.
    Strictly conforms to WBS 2.1 Contract 2 schema specification.
    """
    model_config = ConfigDict(from_attributes=True)

    course_title: str = Field(
        min_length=5,
        max_length=255,
        description="Formal title of the generated course",
    )
    description: str = Field(
        min_length=20,
        description="Comprehensive course overview describing intended audience, outcomes, and syllabus scope",
    )
    modules: List[ModuleDesign] = Field(
        min_length=1,
        description="Curriculum modules composing the course (at least 1 module)",
    )


class LessonUpdate(BaseModel):
    """Schema for instructor edits to a specific lesson prior to approval."""
    title: Optional[str] = Field(default=None, min_length=2, max_length=255)
    estimated_minutes: Optional[int] = Field(default=None, ge=5, le=30)
    learning_objectives: Optional[List[str]] = Field(default=None, min_length=2)
    target_concept_ids: Optional[List[UUID]] = None
    source_chunk_ids: Optional[List[UUID]] = None


class ModuleUpdate(BaseModel):
    """Schema for instructor edits to a module prior to approval."""
    title: Optional[str] = Field(default=None, min_length=2, max_length=255)
    description: Optional[str] = Field(default=None, min_length=5)


class DuplicateTopicMerge(BaseModel):
    """Records consolidation of duplicate or overlapping concepts across documents."""

    canonical_title: str = Field(min_length=2, max_length=255)
    merged_concept_names: List[str] = Field(default_factory=list)
    merged_concept_ids: List[UUID] = Field(default_factory=list)
    source_chunk_ids: List[UUID] = Field(default_factory=list)


class AnalyzedTopic(BaseModel):
    """Normalized source-grounded topic produced by Content Analyst."""

    topic_id: str = Field(min_length=1, max_length=80)
    title: str = Field(min_length=2, max_length=255)
    summary: str = Field(min_length=5)
    difficulty: Literal["BEGINNER", "INTERMEDIATE", "ADVANCED"] = "BEGINNER"
    concept_ids: List[UUID] = Field(min_length=1)
    source_chunk_ids: List[UUID] = Field(min_length=1)
    document_ids: List[UUID] = Field(default_factory=list)
    prerequisite_topic_ids: List[str] = Field(default_factory=list)


class ContentAnalysisOutput(BaseModel):
    """Structured handoff contract emitted by the Content Analyst node."""

    course_id: UUID
    course_title_suggestion: Optional[str] = None
    topics: List[AnalyzedTopic] = Field(min_length=1)
    merged_duplicates: List[DuplicateTopicMerge] = Field(default_factory=list)
    document_count: int = Field(default=1, ge=1)
    uncovered_chunk_ids: List[UUID] = Field(default_factory=list)
    handoff_summary: str = Field(min_length=1, max_length=2000)
    inspected_chunk_ids: List[UUID] = Field(default_factory=list)


class ModuleBlueprint(BaseModel):
    """High-level module slot planned before batched lesson generation."""

    module_sequence: int = Field(ge=1)
    title: str = Field(min_length=2, max_length=255)
    description: str = Field(min_length=5)
    topic_ids: List[str] = Field(min_length=1)


class CourseBlueprint(BaseModel):
    """Top-level hierarchical course structure spanning arbitrary module counts."""

    course_title: str = Field(min_length=5, max_length=255)
    description: str = Field(min_length=20)
    modules: List[ModuleBlueprint] = Field(min_length=1)


class CourseDesignBatchOutput(BaseModel):
    """Bounded subset of ModuleDesign items produced in a single model request."""

    modules: List[ModuleDesign] = Field(min_length=1)


class CoverageMatrix(BaseModel):
    """Maps source concepts, chunks, and documents to designed lessons."""

    total_concepts: int = Field(ge=0)
    covered_concepts: int = Field(ge=0)
    missing_concept_ids: List[UUID] = Field(default_factory=list)
    total_chunks: int = Field(ge=0)
    cited_chunks: int = Field(ge=0)
    uncovered_chunk_ids: List[UUID] = Field(default_factory=list)
    document_coverage: Dict[str, int] = Field(default_factory=dict)
    duplicate_lesson_groups: List[List[str]] = Field(default_factory=list)


class OutlineReviewDecision(BaseModel):
    """Structured outcome emitted by the Outline Reviewer node."""

    decision: Literal["APPROVED", "REVISE", "NEEDS_REVIEW"]
    passed: bool
    revision_round: int = Field(default=0, ge=0)
    findings: List[ReviewFindingContract] = Field(default_factory=list)
    coverage_matrix: CoverageMatrix
    summary: str = Field(min_length=5)
