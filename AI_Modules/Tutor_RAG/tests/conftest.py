"""
Eduvance AI - Tutor RAG Test Fixtures
WBS 4.2 - Course-Specific Tutor Test Suite Fixtures

Provides isolated in-memory database fixtures and synthetic course content for:
- Testing BM25 chunk retrieval and ranking
- Verifying cross-course isolation (preventing cross-tenant data leakage)
- Testing grounded answer synthesis and out-of-scope abstention

Owner: Member 2 (Content and RAG Engineer)
"""

import uuid
from typing import Generator
from uuid import uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from Backend.core.config import settings
from Database.models.all_models import (
    Base,
    Concept,
    ContentChunk,
    Course,
    Document,
    Lesson,
    Module,
    User,
)


@pytest.fixture(autouse=True)
def _disable_default_live_llm(monkeypatch):
    """Prevent accidental live LLM network calls in offline Tutor_RAG tests."""
    monkeypatch.setattr(settings, "LLM_ENABLED", False)


@pytest.fixture
def db_session() -> Generator[Session, None, None]:
    """In-memory SQLite database session fixture with initialized schema."""
    engine = create_engine("sqlite:///:memory:", echo=False)
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(bind=engine)
    session = session_factory()
    try:
        yield session
    finally:
        session.rollback()
        session.close()
        Base.metadata.drop_all(bind=engine)


@pytest.fixture
def seeded_courses(db_session: Session):
    """
    Seeds two distinct courses owned by different users:
    - Course A: Python Programming (owned by User 1) with 4 chunks on functions, loops, recursion
    - Course B: Organic Chemistry (owned by User 2) with 2 chunks on alkanes and alkenes
    """
    user1 = User(
        id=str(uuid4()),
        email="learner1@example.com",
        password_hash="mockhash",
        full_name="Learner One",
        role="LEARNER",
    )
    user2 = User(
        id=str(uuid4()),
        email="learner2@example.com",
        password_hash="mockhash",
        full_name="Learner Two",
        role="LEARNER",
    )
    db_session.add_all([user1, user2])
    db_session.flush()

    # Course A: Python
    course_a = Course(
        id=str(uuid4()),
        user_id=user1.id,
        title="Introduction to Python Programming",
        domain="Computer Science",
        status="ACTIVE",
    )
    # Course B: Chemistry
    course_b = Course(
        id=str(uuid4()),
        user_id=user2.id,
        title="Introductory Organic Chemistry",
        domain="Chemistry",
        status="ACTIVE",
    )
    db_session.add_all([course_a, course_b])
    db_session.flush()

    # Documents for Course A
    doc_a1 = Document(
        id=str(uuid4()),
        course_id=course_a.id,
        filename="python_basics.pdf",
        file_path="mock/python_basics.pdf",
        file_hash_sha256="a"*64,
        page_count=5,
        file_size_bytes=10240,
        upload_status="EXTRACTED",
    )
    doc_a2 = Document(
        id=str(uuid4()),
        course_id=course_a.id,
        filename="advanced_python.pdf",
        file_path="mock/advanced_python.pdf",
        file_hash_sha256="b"*64,
        page_count=8,
        file_size_bytes=20480,
        upload_status="EXTRACTED",
    )

    # Documents for Course B
    doc_b1 = Document(
        id=str(uuid4()),
        course_id=course_b.id,
        filename="organic_chem.pdf",
        file_path="mock/organic_chem.pdf",
        file_hash_sha256="c"*64,
        page_count=12,
        file_size_bytes=30720,
        upload_status="EXTRACTED",
    )
    db_session.add_all([doc_a1, doc_a2, doc_b1])
    db_session.flush()

    # Chunks for Course A (Python)
    chunk_a1 = ContentChunk(
        id=str(uuid4()),
        document_id=doc_a1.id,
        chunk_index=0,
        page_number=1,
        text_content=(
            "Functions in Python are defined using the def keyword followed by the function name "
            "and parentheses. Functions allow code reusability and modular programming."
        ),
        token_count=32,
        metadata_json={"section_header": "Functions and Modular Design"},
    )
    chunk_a2 = ContentChunk(
        id=str(uuid4()),
        document_id=doc_a1.id,
        chunk_index=1,
        page_number=2,
        text_content=(
            "Python loops include for loops and while loops. A for loop iterates over a sequence "
            "such as a list, tuple, or string, executing the block for each element."
        ),
        token_count=35,
        metadata_json={"section_header": "Control Flow and Iteration"},
    )
    chunk_a3 = ContentChunk(
        id=str(uuid4()),
        document_id=doc_a2.id,
        chunk_index=0,
        page_number=4,
        text_content=(
            "Recursion is a programming technique where a function calls itself directly or indirectly "
            "to solve a smaller instance of the same problem. Every recursive function must have a base case "
            "to prevent infinite recursion and stack overflow."
        ),
        token_count=48,
        metadata_json={"section_header": "Recursive Problem Solving"},
    )
    chunk_a4 = ContentChunk(
        id=str(uuid4()),
        document_id=doc_a2.id,
        chunk_index=1,
        page_number=6,
        text_content=(
            "List comprehensions provide a concise way to create lists. Common applications are to make new lists "
            "where each element is the result of some operations applied to each member of another sequence."
        ),
        token_count=39,
        metadata_json={"section_header": "List Comprehensions"},
    )

    # Chunks for Course B (Chemistry)
    chunk_b1 = ContentChunk(
        id=str(uuid4()),
        document_id=doc_b1.id,
        chunk_index=0,
        page_number=1,
        text_content=(
            "Alkanes are saturated hydrocarbons containing only carbon-carbon single bonds. "
            "Methane is the simplest alkane with chemical formula CH4."
        ),
        token_count=28,
        metadata_json={"section_header": "Saturated Hydrocarbons"},
    )
    chunk_b2 = ContentChunk(
        id=str(uuid4()),
        document_id=doc_b1.id,
        chunk_index=1,
        page_number=3,
        text_content=(
            "Alkenes contain at least one carbon-carbon double bond, making them unsaturated hydrocarbons. "
            "They participate in addition reactions such as hydrogenation and halogenation."
        ),
        token_count=31,
        metadata_json={"section_header": "Unsaturated Hydrocarbons"},
    )

    db_session.add_all([chunk_a1, chunk_a2, chunk_a3, chunk_a4, chunk_b1, chunk_b2])
    db_session.flush()

    # Module & Lesson for Course A
    module_a = Module(
        id=str(uuid4()),
        course_id=course_a.id,
        title="Core Python Structures",
        sequence_order=1,
    )
    db_session.add(module_a)
    db_session.flush()

    lesson_a = Lesson(
        id=str(uuid4()),
        module_id=module_a.id,
        title="Recursive Functions",
        sequence_order=1,
        learning_objectives=["Understand recursion", "Identify base cases"],
        target_concept_ids=[],
        source_chunk_ids=[chunk_a3.id],
    )
    db_session.add(lesson_a)
    db_session.commit()

    return {
        "user1": user1,
        "user2": user2,
        "course_a": course_a,
        "course_b": course_b,
        "doc_a1": doc_a1,
        "doc_a2": doc_a2,
        "doc_b1": doc_b1,
        "chunk_a1": chunk_a1,
        "chunk_a2": chunk_a2,
        "chunk_a3": chunk_a3,
        "chunk_a4": chunk_a4,
        "chunk_b1": chunk_b1,
        "chunk_b2": chunk_b2,
        "lesson_a": lesson_a,
    }

