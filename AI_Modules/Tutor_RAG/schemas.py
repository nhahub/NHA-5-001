"""
Eduvance AI - Tutor RAG Data Contracts
WBS 4.2 - Step 1: Agent Contract 4 Schemas

Defines Pydantic v2 validation models strictly adhering to:
- Contract 4 (Tutor Agent) from WBS 2.1 (Architecture & Contracts)
- Database entity representations (Database/models/all_models.py: ContentChunk, Document)

Owner: Member 2 (Content and RAG Engineer)
"""

from typing import List, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TutorQueryRequest(BaseModel):
    """
    Request payload submitted by a learner to query the course-specific tutor.
    """
    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=1,
        max_length=1000,
        description="Natural language question asked by the learner",
    )
    lesson_id: Optional[UUID] = Field(
        default=None,
        description="Optional lesson identifier to scope or prioritize retrieval context",
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Maximum number of relevant chunks to retrieve and cite",
    )

    @field_validator("query")
    @classmethod
    def nonblank_query(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Query must not be empty or whitespace only")
        return trimmed


class CitationItem(BaseModel):
    """
    Direct citation pointing to a source chunk and page anchor.
    Conforms to Contract 4 (TutorResponseOutput.citations[]).
    """
    model_config = ConfigDict(from_attributes=True)

    chunk_id: UUID = Field(
        description="UUID of the grounding content chunk",
    )
    document_name: str = Field(
        min_length=1,
        description="Filename of the originating uploaded document",
    )
    page_number: int = Field(
        ge=1,
        description="1-indexed physical page number anchor within the document",
    )
    matched_text_excerpt: str = Field(
        min_length=1,
        description="Verbatim or highly relevant sentence/passage excerpt providing grounding evidence",
    )


class TutorResponseOutput(BaseModel):
    """
    Root contract output produced by the Course-Specific Tutor Agent.
    Strictly conforms to WBS 2.1 Contract 4 schema specification.
    """
    model_config = ConfigDict(from_attributes=True)

    answer: str = Field(
        min_length=5,
        description="Pedagogical, source-grounded answer or abstention message (min 5 chars)",
    )
    is_abstention: bool = Field(
        description="True if the tutor abstained due to insufficient or out-of-scope context",
    )
    abstention_reason: Optional[str] = Field(
        default=None,
        description="Detailed explanation of why an answer could not be grounded in course materials",
    )
    confidence_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Estimated retrieval and grounding confidence score between 0.0 and 1.0",
    )
    citations: List[CitationItem] = Field(
        default_factory=list,
        description="List of grounding citations supporting the answer",
    )

    @field_validator("answer")
    @classmethod
    def validate_answer_length(cls, value: str) -> str:
        if len(value.strip()) < 5:
            raise ValueError("Answer must contain at least 5 characters")
        return value.strip()

