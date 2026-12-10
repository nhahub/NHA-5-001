"""Automated verification test suite for WBS 7.3: Verify submission package and complete handover.

Validates:
1. Documentation presence and academic completeness for the 10 submission items.
2. Section 11 checklist verification audit in SUBMISSION_AND_HANDOVER_VERIFICATION.md.
3. Security hygiene and credential protection in .gitignore and .env.example.
4. Operational readiness and APPROVED status invariant for course 214467ee-69f7-4d29-b26d-040c074e72f1.
5. Live and readiness health probe availability.
6. RACI contribution matrix and member documentation completeness across Members 1–4.
"""

from pathlib import Path
import sqlite3
import pytest
from fastapi.testclient import TestClient
from Backend.main import create_app

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DOCS_DIR = REPO_ROOT / "Documentation"
MEMBERS_DIR = REPO_ROOT / "members"
APPROVED_COURSE_ID = "214467ee-69f7-4d29-b26d-040c074e72f1"
DB_PATH = REPO_ROOT / "Database" / "eduvance.db"


def test_submission_package_documentation_presence():
    """Validates that all mandatory submission documents exist, are non-empty, and comprehensive."""
    mandatory_docs = {
        "README.md": REPO_ROOT / "README.md",
        "GRADUATION_PROJECT_REPORT.md": DOCS_DIR / "GRADUATION_PROJECT_REPORT.md",
        "DEFENSE_PRESENTATION_AND_DEMO_GUIDE.md": DOCS_DIR / "DEFENSE_PRESENTATION_AND_DEMO_GUIDE.md",
        "WORKFLOW.md": DOCS_DIR / "WORKFLOW.md",
        "SUBMISSION_AND_HANDOVER_VERIFICATION.md": DOCS_DIR / "SUBMISSION_AND_HANDOVER_VERIFICATION.md",
        "Task_WBS_7.3.md": MEMBERS_DIR / "member_1" / "Task_WBS_7.3_Verify_Submission_Package_and_Complete_Handover.md",
    }

    for doc_name, doc_path in mandatory_docs.items():
        assert doc_path.exists(), f"Mandatory submission document missing: {doc_name}"
        content = doc_path.read_text(encoding="utf-8")
        assert len(content.strip()) > 500, f"Document {doc_name} is too short or empty."


def test_ten_submission_package_items_verified():
    """Validates that SUBMISSION_AND_HANDOVER_VERIFICATION.md explicitly addresses all 10 Plan.md items."""
    handover_path = DOCS_DIR / "SUBMISSION_AND_HANDOVER_VERIFICATION.md"
    assert handover_path.exists()
    content = handover_path.read_text(encoding="utf-8").lower()

    required_keywords = [
        "working prototype",
        "protected credentials",
        "graduation project report",
        "architecture and data diagrams",
        "evaluation package",
        "user guide & technical guide",
        "defense presentation",
        "backup demonstration video",
        "contribution statement",
        "future-work backlog",
    ]

    for kw in required_keywords:
        assert kw in content, f"Missing submission item audit for: '{kw}'"


def test_security_and_credential_hygiene():
    """Validates that security rules prevent secret leaks and sensitive files are git-ignored."""
    gitignore_path = REPO_ROOT / ".gitignore"
    assert gitignore_path.exists()
    gitignore_content = gitignore_path.read_text(encoding="utf-8")

    # Verify critical ignore rules
    assert ".env" in gitignore_content
    assert ".venv" in gitignore_content
    assert "*.db" in gitignore_content or "eduvance.db" in gitignore_content

    # Verify .env.example contains no real secrets
    env_example_path = REPO_ROOT / "Backend" / ".env.example"
    assert env_example_path.exists()
    env_content = env_example_path.read_text(encoding="utf-8")
    assert 'EDUVANCE_SECRET_KEY=""' in env_content or "EDUVANCE_SECRET_KEY=" in env_content
    # Must not contain actual 48-byte secret key in template
    assert "placeholder" in env_content.lower() or '""' in env_content


def test_approved_course_handover_readiness():
    """Validates that approved course 214467ee-69f7-4d29-b26d-040c074e72f1 is strictly APPROVED with complete assets."""
    assert DB_PATH.exists(), f"Database not found at {DB_PATH}"

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # 1. Course Status Invariant
    cursor.execute("SELECT status, title FROM courses WHERE id = ?", (APPROVED_COURSE_ID,))
    course_row = cursor.fetchone()
    assert course_row is not None, f"Approved course {APPROVED_COURSE_ID} not found"
    status, title = course_row
    assert status == "APPROVED", f"Course status invariant violated: expected 'APPROVED', found '{status}'"

    # 2. Outline modules and lessons
    cursor.execute("SELECT id FROM modules WHERE course_id = ?", (APPROVED_COURSE_ID,))
    module_rows = cursor.fetchall()
    assert len(module_rows) >= 4, f"Expected >= 4 modules, found {len(module_rows)}"

    cursor.execute(
        """
        SELECT l.id 
        FROM lessons l 
        JOIN modules m ON l.module_id = m.id 
        WHERE m.course_id = ?
        """,
        (APPROVED_COURSE_ID,),
    )
    lesson_rows = cursor.fetchall()
    assert len(lesson_rows) >= 8, f"Expected >= 8 lessons, found {len(lesson_rows)}"

    # 3. Quizzes and practical exercises
    cursor.execute(
        """
        SELECT q.id, COUNT(qq.id) 
        FROM quizzes q 
        JOIN quiz_questions qq ON q.id = qq.quiz_id 
        JOIN lessons l ON q.lesson_id = l.id 
        JOIN modules m ON l.module_id = m.id 
        WHERE m.course_id = ? 
        GROUP BY q.id
        """,
        (APPROVED_COURSE_ID,),
    )
    quiz_rows = cursor.fetchall()
    assert len(quiz_rows) >= 8, f"Expected >= 8 quizzes, found {len(quiz_rows)}"
    total_questions = sum(r[1] for r in quiz_rows)
    assert total_questions >= 40, f"Expected >= 40 quiz questions, found {total_questions}"

    cursor.execute(
        """
        SELECT pe.id 
        FROM practical_exercises pe 
        JOIN lessons l ON pe.lesson_id = l.id 
        JOIN modules m ON l.module_id = m.id 
        WHERE m.course_id = ?
        """,
        (APPROVED_COURSE_ID,),
    )
    exercise_rows = cursor.fetchall()
    assert len(exercise_rows) >= 8, f"Expected >= 8 practical exercises, found {len(exercise_rows)}"

    # 5. Video asset files on disk
    cursor.execute(
        """
        SELECT va.video_path, va.generation_status
        FROM video_assets va
        JOIN lessons l ON va.lesson_id = l.id
        JOIN modules m ON l.module_id = m.id
        WHERE m.course_id = ?
        """,
        (APPROVED_COURSE_ID,),
    )
    video_rows = cursor.fetchall()
    assert len(video_rows) >= 8, f"Expected >= 8 video assets, found {len(video_rows)}"
    for v_path, v_status in video_rows:
        assert v_status == "COMPLETED"
        p = Path(v_path)
        assert p.exists(), f"Video file {p} missing on disk"
        assert p.stat().st_size > 1_000_000

    conn.close()


def test_reproducible_commands_and_health_endpoints(migrated_demo_engine):
    """Validate health against an explicitly migrated disposable demo snapshot."""
    client = TestClient(create_app(migrated_demo_engine))

    live_res = client.get("/health/live")
    assert live_res.status_code == 200
    live_data = live_res.json()
    assert live_data.get("status") in ("live", "alive")

    ready_res = client.get("/health/ready")
    assert ready_res.status_code == 200
    ready_data = ready_res.json()
    assert ready_data.get("status") == "ready"


def test_team_contribution_raci_completeness():
    """Validates that all four team members have documentation and verified tasks."""
    for member_id in ["member_1", "member_2", "member_3", "member_4"]:
        member_dir = MEMBERS_DIR / member_id
        assert member_dir.exists(), f"Member directory missing: {member_dir}"
        task_files = list(member_dir.glob("*.md"))
        assert len(task_files) >= 2, f"Expected multiple task documents for {member_id}, found {len(task_files)}"
