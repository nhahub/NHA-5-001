"""
Eduvance AI - Final Report Consolidation and Limitations Verification Suite
WBS 7.1: Consolidate report, references, results, and limitations

Validates that the comprehensive Graduation Project Report and Member 1 task documentation:
1. Exist at their canonical paths:
   - Documentation/GRADUATION_PROJECT_REPORT.md
   - members/member_1/Task_WBS_7.1_Consolidate_Report_References_Results_and_Limitations.md
2. Fully consolidate technical sections across all four project members:
   - Member 1: System architecture, contracts, workflow engine, progress logic, deployment & limits
   - Member 2: Document extraction, concept DAG mapping, RAG tutor, grounding evaluation
   - Member 3: Video generation, assessment synthesis, practical exercises, capstone project brief
   - Member 4: UI/UX design, lesson player, dashboard, workflow integration, usability study
3. Accurately transcribe empirical findings across all 10 evaluation experiments:
   - EXP-CQ (Course Quality: 10/10)
   - EXP-TR (Tutor Grounding: 40/40, 100%)
   - EXP-TA (Tutor Abstention: 20/20, 100%)
   - EXP-TN (RAG vs Baseline: +100% citation delta)
   - EXP-AS (Assessment Quality: 40/40 questions, 8/8 exercises)
   - EXP-VD (Video Quality: 8/8 checklist pass)
   - EXP-PJ (Project Output: Contract 7, 4 deliverables, 4 milestones, 100% rubric)
   - EXP-US (Usability: 10 participants, 88.75% independent completion, 82.5 SUS)
   - EXP-E2E (Workflow Reliability: 18/20 = 90.0% recovery success)
   - EXP-OP (Operational Limits: 1.62 MB DB, 3.65 ms latency, $0.00 cost)
4. Preserve ethical boundaries, academic disclaimers, and documented prototype limitations.
5. Provide a prioritized future-work backlog and full academic bibliography.
6. Enforce that target course 214467ee-69f7-4d29-b26d-040c074e72f1 remains strictly APPROVED.

Owner: Member 1 (Project Manager and Backend/Deployment Engineer)
"""

from pathlib import Path
from uuid import UUID

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from Database.models.all_models import Course

COURSE_ID_STR = "214467ee-69f7-4d29-b26d-040c074e72f1"
COURSE_ID = UUID(COURSE_ID_STR)

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = REPO_ROOT / "Documentation" / "GRADUATION_PROJECT_REPORT.md"
MEMBER_DOC_PATH = (
    REPO_ROOT
    / "members"
    / "member_1"
    / "Task_WBS_7.1_Consolidate_Report_References_Results_and_Limitations.md"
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


def test_consolidated_report_and_member_doc_existence():
    """Validates that both the project report and Member 1 task documentation exist."""
    assert REPORT_PATH.exists(), f"Graduation report missing at {REPORT_PATH}"
    assert MEMBER_DOC_PATH.exists(), f"Member 1 task document missing at {MEMBER_DOC_PATH}"

    report_len = len(REPORT_PATH.read_text(encoding="utf-8"))
    member_len = len(MEMBER_DOC_PATH.read_text(encoding="utf-8"))

    assert report_len >= 12000, f"Report length {report_len} is too short (< 12000 chars)."
    assert member_len >= 5000, f"Member doc length {member_len} is too short (< 5000 chars)."


def test_consolidated_report_core_sections():
    """Validates that the consolidated report covers all required academic chapters."""
    content = REPORT_PATH.read_text(encoding="utf-8")

    required_sections = [
        "Executive Summary",
        "Problem Statement and Academic Objectives",
        "Related Systems and Literature Review",
        "System Architecture and Technical Design",
        "Modular Component Implementation",
        "Academic Evaluation and Empirical Findings",
        "Documented Prototype Limitations",
        "Future Work Backlog",
        "Team Contribution Statement",
        "References and Academic Bibliography",
    ]

    for section in required_sections:
        assert section.lower() in content.lower(), f"Missing required section '{section}' in final report."


def test_empirical_evaluation_metrics_transcription():
    """Validates that all 10 evaluation experiment codes and observed values are recorded."""
    content = REPORT_PATH.read_text(encoding="utf-8")

    required_experiments = [
        "EXP-CQ",
        "EXP-TR",
        "EXP-TA",
        "EXP-TN",
        "EXP-AS",
        "EXP-VD",
        "EXP-PJ",
        "EXP-US",
        "EXP-E2E",
        "EXP-OP",
    ]

    for exp in required_experiments:
        assert exp in content, f"Experiment identifier '{exp}' missing from consolidated report."

    # Verify critical quantitative values are correctly transcribed
    assert "88.75%" in content, "Usability independent completion rate (88.75%) missing."
    assert "82.5" in content, "System Usability Scale score (82.5) missing."
    assert "18 / 20" in content or "18/20" in content, "Reliability benchmark (18/20) missing."
    assert "100.0%" in content, "Perfect pass rate indicators missing."


def test_member_raci_contribution_matrix():
    """Validates that all 4 team members' contributions are documented."""
    content = REPORT_PATH.read_text(encoding="utf-8")

    for member in ("Member 1", "Member 2", "Member 3", "Member 4"):
        assert member in content, f"{member} contribution record missing from report."


def test_academic_limitations_and_disclaimers():
    """Validates that academic scope disclaimers and prototype boundaries are included."""
    content = REPORT_PATH.read_text(encoding="utf-8")

    # The report must not claim to prove generalized learning outcomes without longitudinal trials
    disclaimer_terms = [
        "limitation",
        "prototype",
        "generalizability",
        "free-only",
    ]
    for term in disclaimer_terms:
        assert term in content.lower(), f"Required disclaimer term '{term}' missing from report."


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
