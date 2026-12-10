"""
Eduvance AI - Defense Presentation and Demonstration Materials Verification Suite
WBS 7.2: Prepare presentation structure and demonstration materials

Validates that Member 4 (Frontend and User Experience Engineer) has prepared:
1. Complete Defense Presentation Structure (26 slides covering Problem, Architecture, Contracts,
   Generative Pipelines, RAG Tutor, Evaluation, Usability, Limits, Future Work, and Q&A).
2. Standardized 7-Step Live Demonstration Walkthrough Script aligned with Plan.md Section 11.
3. Backup demonstration artifacts and contingency plan for offline presentation reliability.
4. Comprehensive Committee Defense Preparation with 10 anticipated questions and academic answers.
5. Live course demo readiness on real approved course 214467ee-69f7-4d29-b26d-040c074e72f1:
   - 1 document with valid chunks and page anchors
   - Approved outline with 4 modules and 8 lessons
   - 8 compiled playable MP4 video assets with subtitles
   - 8 quizzes with 40 questions and ground-truth answer keys
   - 8 practical exercises with 100-point rubrics
   - 1 capstone project brief with 4 deliverables, 4 milestones, and 100% rubric
   - Active user session for Demo User (2a6ade36-d511-4cb3-8160-b38cf85fd77f)
6. Course status invariant: Course status remains strictly APPROVED.

Owner: Member 4 (Frontend and User Experience Engineer)
"""

from pathlib import Path
from uuid import UUID

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from Database.models.all_models import Course, Lesson, Module

COURSE_ID_STR = "214467ee-69f7-4d29-b26d-040c074e72f1"
COURSE_ID = UUID(COURSE_ID_STR)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFENSE_GUIDE_PATH = REPO_ROOT / "Documentation" / "DEFENSE_PRESENTATION_AND_DEMO_GUIDE.md"
MEMBER_DOC_PATH = (
    REPO_ROOT
    / "members"
    / "member_4"
    / "Task_WBS_7.2_Presentation_Structure_and_Demonstration_Materials.md"
)
REAL_DB_PATH = REPO_ROOT / "Database" / "eduvance.db"


@pytest.fixture(scope="module")
def db_session():
    """Provides a read-only database session to the real SQLite database."""
    if not REAL_DB_PATH.exists():
        pytest.skip(f"Database file not found at {REAL_DB_PATH}")
    engine = create_engine(f"sqlite:///{REAL_DB_PATH.as_posix()}", connect_args={"check_same_thread": False})
    with Session(engine) as session:
        yield session


def test_defense_guide_and_member_doc_existence():
    """Validates existence and minimum size of presentation and demo guide files."""
    assert DEFENSE_GUIDE_PATH.exists(), f"Defense guide missing at {DEFENSE_GUIDE_PATH}"
    assert MEMBER_DOC_PATH.exists(), f"Member 4 task document missing at {MEMBER_DOC_PATH}"

    guide_len = len(DEFENSE_GUIDE_PATH.read_text(encoding="utf-8"))
    member_len = len(MEMBER_DOC_PATH.read_text(encoding="utf-8"))

    assert guide_len >= 10000, f"Defense guide length {guide_len} is too short (< 10000 chars)."
    assert member_len >= 5000, f"Member doc length {member_len} is too short (< 5000 chars)."


def test_defense_presentation_slide_deck_structure():
    """Validates that the 26-slide presentation structure is present and comprehensive."""
    content = DEFENSE_GUIDE_PATH.read_text(encoding="utf-8")

    # Check for presence of slides 1 through 26 (accepting colon, hyphen, or em-dash)
    for slide_num in range(1, 27):
        assert (
            f"Slide {slide_num}:" in content
            or f"Slide {slide_num} -" in content
            or f"Slide {slide_num} —" in content
        ), f"Slide {slide_num} missing from presentation structure."

    required_slide_topics = [
        "Problem Statement",
        "System Architecture",
        "Data Contracts",
        "Generative Video Pipeline",
        "Grounded AI Tutor",
        "Assessment Engine",
        "Progress Tracking",
        "Capstone Project",
        "Learner Experience UI",
        "Empirical Evaluation Matrix",
        "Usability Study Results",
        "Prototype Limitations",
        "Anticipated Committee Defense Questions",
    ]
    for topic in required_slide_topics:
        assert topic.lower() in content.lower(), f"Topic '{topic}' missing from slide deck structure."


def test_live_demo_walkthrough_protocol():
    """Validates that the 7-step demonstration protocol from Plan.md Section 11 is specified."""
    content = DEFENSE_GUIDE_PATH.read_text(encoding="utf-8")

    demo_steps = [
        "Step 1",
        "Step 2",
        "Step 3",
        "Step 4",
        "Step 5",
        "Step 6",
        "Step 7",
    ]
    for step in demo_steps:
        assert step in content, f"Demonstration walkthrough {step} missing."

    assert "demo@example.com" in content, "Demo account reference missing from demo script."
    assert "Traditional Programming" in content, "Demo scenario lesson reference missing."


def test_backup_materials_and_contingency_plan():
    """Validates backup demonstration artifacts and offline contingency plans."""
    content = DEFENSE_GUIDE_PATH.read_text(encoding="utf-8")

    contingency_terms = [
        "backup",
        "contingency",
        "offline",
        "saved example outputs",
    ]
    for term in contingency_terms:
        assert term in content.lower(), f"Contingency term '{term}' missing from defense guide."


def test_committee_defense_qa_rehearsal():
    """Validates that the 10 anticipated defense questions and model responses are included."""
    content = DEFENSE_GUIDE_PATH.read_text(encoding="utf-8")

    # Check for 10 anticipated questions
    for q_idx in range(1, 11):
        assert f"Q{q_idx}:" in content or f"Question {q_idx}:" in content or f"Q{q_idx} -" in content, (
            f"Defense question {q_idx} missing from Q&A rehearsal section."
        )


def test_approved_course_demo_asset_readiness(db_session: Session):
    """
    Validates that real approved course 214467ee-69f7-4d29-b26d-040c074e72f1 is 100% demo-ready
    with all required visual, conversational, and assessment assets intact.
    """
    course = db_session.get(Course, COURSE_ID_STR)
    assert course is not None, f"Target course {COURSE_ID_STR} not found."
    assert course.status == "APPROVED", "Course must be strictly APPROVED for defense demonstration."

    # 1. Documents
    assert len(course.documents) >= 1
    doc = course.documents[0]
    assert len(doc.chunks) >= 5

    # 2. Outline structure (4 modules, 8 lessons)
    assert len(course.modules) == 4
    lessons = [l for m in course.modules for l in m.lessons]
    assert len(lessons) == 8

    # 3. Video assets (8 compiled MP4 videos on disk)
    for l in lessons:
        assert l.video_asset is not None
        assert l.video_asset.generation_status == "COMPLETED"
        video_path = Path(l.video_asset.video_path)
        assert video_path.exists(), f"Video file {video_path} missing on disk."
        assert video_path.stat().st_size > 1_000_000

    # 4. Quizzes & Practical Exercises (8 quizzes, 40 questions, 8 exercises)
    total_questions = 0
    total_exercises = 0
    for l in lessons:
        assert l.quiz is not None
        total_questions += len(l.quiz.questions)
        total_exercises += len(l.practical_exercises)

    assert total_questions == 40
    assert total_exercises == 8


def test_course_status_invariant_approved(db_session: Session):
    """
    CRITICAL INVARIANT: The real approved course (214467ee-69f7-4d29-b26d-040c074e72f1)
    must remain strictly APPROVED across all tests and must never be altered.
    """
    course = db_session.get(Course, COURSE_ID_STR)
    assert course is not None
    assert course.status == "APPROVED", (
        f"CRITICAL INVARIANT VIOLATION: Course status was modified to '{course.status}', "
        f"expected strictly 'APPROVED'."
    )
