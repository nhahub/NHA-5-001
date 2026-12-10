"""
Eduvance AI - Assessment Storage, Scoring & Telemetry APIs Tests
WBS 5.2 - Verification of Server-Side Scoring, Progress & Mastery Sync

Tests:
- Server-side deterministic quiz scoring and pass/fail evaluation
- Tamper-proof scoring (client-injected scores/passed flags strictly ignored)
- Concept mastery updates (mastery_score and needs_revision threshold)
- Lesson progress synchronization (quiz_completed and status transitions)
- Quiz submission and latest result retrieval REST APIs
- Practical exercise submission and audit event logging
- Lesson-level events query and course concept mastery summary APIs
- Multi-tenant isolation (foreign learners rejected with 404)

Owner: Member 1 (Project Manager and Backend/Deployment Engineer)
"""

from pathlib import Path
from uuid import UUID, uuid4

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from Backend.core.config import Settings
from Backend.main import create_app
from Backend.services.event_service import EventService
from Backend.services.storage_service import StorageService
from Database.models.all_models import (
    Base,
    Concept,
    ConceptMastery,
    ContentChunk,
    Course,
    Document,
    LearnerEvent,
    Lesson,
    LessonProgress,
    Module,
    PracticalExercise,
    Quiz,
    QuizQuestion,
    User,
)


@pytest.fixture
def scoring_env(tmp_path):
    """Sets up an in-memory SQLite database and test environment with Alice and Bob."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    config = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")

    storage_dir = tmp_path / "storage"
    storage_dir.mkdir(parents=True, exist_ok=True)
    storage = StorageService(str(storage_dir))
    settings = Settings(_env_file=None, SECRET_KEY="test-only-scoring-api-key-" * 3, STORAGE_DIR=str(storage_dir))

    with TestClient(create_app(engine, settings, storage=storage)) as client:
        # Register Alice (Course Owner)
        alice_cred = {"email": "alice_inst@eduvance.ai", "password": "secure-password-123"}
        reg_alice = client.post("/api/v1/auth/register", json={**alice_cred, "full_name": "Alice Instructor"})
        login_alice = client.post("/api/v1/auth/login", json=alice_cred)
        alice_token = login_alice.json()["access_token"]
        alice_headers = {"Authorization": f"Bearer {alice_token}"}
        alice_id = reg_alice.json()["id"]

        # Register Bob (Foreign User)
        bob_cred = {"email": "bob_learn@eduvance.ai", "password": "secure-password-123"}
        reg_bob = client.post("/api/v1/auth/register", json={**bob_cred, "full_name": "Bob Learner"})
        login_bob = client.post("/api/v1/auth/login", json=bob_cred)
        bob_token = login_bob.json()["access_token"]
        bob_headers = {"Authorization": f"Bearer {bob_token}"}
        bob_id = reg_bob.json()["id"]

        # Seed course with modules, lessons, concepts, quizzes, questions, and exercises
        with Session(engine) as session:
            course = Course(
                id=str(uuid4()),
                user_id=alice_id,
                title="Advanced Cloud Security",
                domain="CYBERSECURITY",
                status="APPROVED",
            )
            session.add(course)
            session.flush()

            doc = Document(
                id=str(uuid4()),
                course_id=course.id,
                filename="cloud_sec.pdf",
                file_path="mock/cloud_sec.pdf",
                file_hash_sha256="2" * 64,
                page_count=5,
                file_size_bytes=4096,
                upload_status="EXTRACTED",
            )
            session.add(doc)
            session.flush()

            chunk = ContentChunk(
                id=str(uuid4()),
                document_id=doc.id,
                chunk_index=0,
                page_number=1,
                text_content="Identity and Access Management (IAM) governs least-privilege cloud access.",
                token_count=15,
            )
            session.add(chunk)
            session.flush()

            concept = Concept(
                id=str(uuid4()),
                course_id=course.id,
                name="Cloud IAM Governance",
                description="Principles of least privilege, role-based access control, and identity federation.",
            )
            session.add(concept)
            session.flush()

            module = Module(
                id=str(uuid4()),
                course_id=course.id,
                title="Module 1: Access Control",
                sequence_order=1,
            )
            session.add(module)
            session.flush()

            lesson = Lesson(
                id=str(uuid4()),
                module_id=module.id,
                title="Lesson 1: IAM Policies and Roles",
                sequence_order=1,
                learning_objectives=["Configure least-privilege IAM policies."],
                target_concept_ids=[concept.id],
                source_chunk_ids=[chunk.id],
            )
            session.add(lesson)
            session.flush()

            # Create stored Quiz with 4 questions
            quiz = Quiz(
                id=str(uuid4()),
                lesson_id=lesson.id,
                passing_score=70,
            )
            session.add(quiz)
            session.flush()

            q1 = QuizQuestion(
                id=str(uuid4()),
                quiz_id=quiz.id,
                question_text="IAM policies enforce least privilege in cloud environments.",
                question_type="TRUE_FALSE",
                options=["True", "False"],
                correct_answer="True",
                explanation="IAM policies explicitly restrict access to required operations.",
                target_concept_id=concept.id,
                source_chunk_id=chunk.id,
                sequence_order=1,
            )
            q2 = QuizQuestion(
                id=str(uuid4()),
                quiz_id=quiz.id,
                question_text="Which mechanism delegates temporary security credentials?",
                question_type="MCQ",
                options=["IAM Role", "Root Password", "Hardcoded API Key", "Anonymous Access"],
                correct_answer="IAM Role",
                explanation="IAM roles grant temporary scoped tokens via STS.",
                target_concept_id=concept.id,
                source_chunk_id=chunk.id,
                sequence_order=2,
            )
            q3 = QuizQuestion(
                id=str(uuid4()),
                quiz_id=quiz.id,
                question_text="Role-based access control eliminates the need for monitoring.",
                question_type="TRUE_FALSE",
                options=["True", "False"],
                correct_answer="False",
                explanation="Continuous audit logging (e.g. CloudTrail) is essential.",
                target_concept_id=concept.id,
                source_chunk_id=chunk.id,
                sequence_order=3,
            )
            q4 = QuizQuestion(
                id=str(uuid4()),
                quiz_id=quiz.id,
                question_text="Which principle recommends giving only necessary permissions?",
                question_type="MCQ",
                options=["Least Privilege", "Maximum Access", "Unrestricted Root", "Static Tokens"],
                correct_answer="Least Privilege",
                explanation="Least privilege restricts access to minimal required scope.",
                target_concept_id=concept.id,
                source_chunk_id=chunk.id,
                sequence_order=4,
            )
            session.add_all([q1, q2, q3, q4])

            # Practical exercise
            exercise = PracticalExercise(
                id=str(uuid4()),
                lesson_id=lesson.id,
                prompt="Construct an IAM policy allowing read-only access to S3 bucket 'finance-reports'.",
                deliverable_description="JSON policy definition and verification CLI command.",
                starter_template="{\n  \"Version\": \"2012-10-17\",\n  \"Statement\": []\n}",
                rubric_criteria=[
                    {"criterion": "Policy Syntax", "points": 50, "description": "Valid IAM statement syntax"},
                    {"criterion": "Least Privilege Action", "points": 50, "description": "Only s3:GetObject allowed"},
                ],
            )
            session.add(exercise)
            session.commit()

            course_id = course.id
            lesson_id = lesson.id
            quiz_id = quiz.id
            exercise_id = exercise.id
            concept_id = concept.id
            questions = [
                {"id": q1.id, "num": 1, "correct": q1.correct_answer},
                {"id": q2.id, "num": 2, "correct": q2.correct_answer},
                {"id": q3.id, "num": 3, "correct": q3.correct_answer},
                {"id": q4.id, "num": 4, "correct": q4.correct_answer},
            ]

        yield {
            "client": client,
            "engine": engine,
            "alice_headers": alice_headers,
            "bob_headers": bob_headers,
            "alice_id": alice_id,
            "bob_id": bob_id,
            "course_id": course_id,
            "lesson_id": lesson_id,
            "quiz_id": quiz_id,
            "exercise_id": exercise_id,
            "concept_id": concept_id,
            "questions": questions,
        }


def test_quiz_submission_direct_api_passing_score(scoring_env):
    """
    Verifies POST /quiz/submit:
    - Answers scored strictly server-side (100% correct).
    - Response returns QuizResult with passed=True and mastered_concept_ids.
    - Database records QUIZ_ATTEMPT LearnerEvent.
    - LessonProgress marks quiz_completed=True.
    - ConceptMastery records 100.0% and needs_revision=False.
    """
    env = scoring_env
    client = env["client"]
    course_id = env["course_id"]
    lesson_id = env["lesson_id"]
    questions = env["questions"]

    # Submit answers keyed by question ID
    answers = {q["id"]: q["correct"] for q in questions}

    resp = client.post(
        f"/api/v1/courses/{course_id}/lessons/{lesson_id}/quiz/submit",
        headers=env["alice_headers"],
        json={"lesson_id": lesson_id, "answers": answers},
    )
    assert resp.status_code == 200, resp.text
    result = resp.json()

    assert result["lesson_id"] == lesson_id
    assert result["total_questions"] == 4
    assert result["correct_count"] == 4
    assert result["score_percentage"] == 100.0
    assert result["passed"] is True
    assert result["passing_score_percentage"] == 70
    assert len(result["evaluations"]) == 4
    assert len(result["mastered_concept_ids"]) == 1
    assert len(result["revision_recommended_concept_ids"]) == 0
    assert "Congratulations" in result["recommendation_message"]

    # Verify Database State
    with Session(env["engine"]) as session:
        # 1. LearnerEvent
        events = session.query(LearnerEvent).filter_by(
            user_id=env["alice_id"],
            lesson_id=lesson_id,
            event_type="QUIZ_ATTEMPT",
        ).all()
        assert len(events) == 1
        assert events[0].payload["score_percentage"] == 100.0
        assert events[0].payload["passed"] is True

        # 2. LessonProgress
        prog = session.query(LessonProgress).filter_by(
            user_id=env["alice_id"],
            lesson_id=lesson_id,
        ).first()
        assert prog is not None
        assert prog.quiz_completed is True
        assert prog.status == "IN_PROGRESS"  # Video not completed yet

        # 3. ConceptMastery
        cm = session.query(ConceptMastery).filter_by(
            user_id=env["alice_id"],
            concept_id=env["concept_id"],
        ).first()
        assert cm is not None
        assert cm.mastery_score == 100.0
        assert cm.needs_revision is False


def test_quiz_submission_with_sequence_order_keys(scoring_env):
    """Verifies that submitting answers keyed by question_number (1, 2, 3...) is seamlessly accepted."""
    env = scoring_env
    client = env["client"]
    course_id = env["course_id"]
    lesson_id = env["lesson_id"]
    questions = env["questions"]

    # Answers keyed by sequence number ("1", "2", ...)
    answers_by_num = {str(q["num"]): q["correct"] for q in questions}

    resp = client.post(
        f"/api/v1/courses/{course_id}/lessons/{lesson_id}/quiz/submit",
        headers=env["alice_headers"],
        json={"lesson_id": lesson_id, "answers": answers_by_num},
    )
    assert resp.status_code == 200, resp.text
    result = resp.json()
    assert result["score_percentage"] == 100.0
    assert result["passed"] is True


def test_quiz_submission_failing_score_triggers_revision(scoring_env):
    """
    Verifies that a failing quiz score (< 70%):
    - Returns passed=False.
    - Sets needs_revision=True on ConceptMastery.
    - Returns explainable remedial recommendation message.
    - Does NOT mark quiz_completed=True in LessonProgress.
    """
    env = scoring_env
    client = env["client"]
    course_id = env["course_id"]
    lesson_id = env["lesson_id"]
    questions = env["questions"]

    # Only answer Q1 correctly (1 out of 4 = 25.0%)
    answers = {
        questions[0]["id"]: questions[0]["correct"],
        questions[1]["id"]: "Wrong Option",
        questions[2]["id"]: "Wrong Option",
        questions[3]["id"]: "Wrong Option",
    }

    resp = client.post(
        f"/api/v1/courses/{course_id}/lessons/{lesson_id}/quiz/submit",
        headers=env["alice_headers"],
        json={"lesson_id": lesson_id, "answers": answers},
    )
    assert resp.status_code == 200, resp.text
    result = resp.json()

    assert result["score_percentage"] == 25.0
    assert result["passed"] is False
    assert result["correct_count"] == 1
    assert len(result["revision_recommended_concept_ids"]) == 1
    assert "Revision is recommended" in result["recommendation_message"]

    # Verify ConceptMastery in DB
    with Session(env["engine"]) as session:
        cm = session.query(ConceptMastery).filter_by(
            user_id=env["alice_id"],
            concept_id=env["concept_id"],
        ).first()
        assert cm is not None
        assert cm.mastery_score == 25.0
        assert cm.needs_revision is True

        prog = session.query(LessonProgress).filter_by(
            user_id=env["alice_id"],
            lesson_id=lesson_id,
        ).first()
        assert prog.quiz_completed is False


def test_tamper_proof_server_scoring_via_event_api(scoring_env):
    """
    Verifies that client cannot fake score or passed status via POST /api/v1/events:
    The server recalculates everything from database truth.
    """
    env = scoring_env
    client = env["client"]
    course_id = env["course_id"]
    lesson_id = env["lesson_id"]
    questions = env["questions"]

    # Client submits wrong answers but claims 100% and passed=True
    tampered_payload = {
        "course_id": course_id,
        "lesson_id": lesson_id,
        "event_type": "QUIZ_ATTEMPT",
        "payload": {
            "answers": {q["id"]: "Incorrect Answer" for q in questions},
            "score_percentage": 100.0,
            "passed": True,
            "concept_scores": {env["concept_id"]: 100.0},
        },
    }

    resp = client.post("/api/v1/events", headers=env["alice_headers"], json=tampered_payload)
    assert resp.status_code == 201
    event_data = resp.json()

    # Server MUST have overwritten the faked score with 0.0%
    assert event_data["payload"]["score_percentage"] == 0.0
    assert event_data["payload"]["passed"] is False


def test_quiz_submission_rejects_unknown_questions(scoring_env):
    """Verifies that submitting answers containing non-existent question IDs is rejected with HTTP 400."""
    env = scoring_env
    client = env["client"]
    course_id = env["course_id"]
    lesson_id = env["lesson_id"]

    fake_answers = {str(uuid4()): "True"}

    resp = client.post(
        f"/api/v1/courses/{course_id}/lessons/{lesson_id}/quiz/submit",
        headers=env["alice_headers"],
        json={"lesson_id": lesson_id, "answers": fake_answers},
    )
    assert resp.status_code == 400
    assert "Unknown question" in resp.json()["detail"]


def test_get_latest_quiz_result_api(scoring_env):
    """Verifies GET /quiz/result retrieves the latest scored attempt."""
    env = scoring_env
    client = env["client"]
    course_id = env["course_id"]
    lesson_id = env["lesson_id"]
    questions = env["questions"]

    # Before submission: returns 404
    get_res_before = client.get(
        f"/api/v1/courses/{course_id}/lessons/{lesson_id}/quiz/result",
        headers=env["alice_headers"],
    )
    assert get_res_before.status_code == 404

    # Submit passing quiz
    client.post(
        f"/api/v1/courses/{course_id}/lessons/{lesson_id}/quiz/submit",
        headers=env["alice_headers"],
        json={"lesson_id": lesson_id, "answers": {q["id"]: q["correct"] for q in questions}},
    )

    # After submission: returns latest result
    get_res_after = client.get(
        f"/api/v1/courses/{course_id}/lessons/{lesson_id}/quiz/result",
        headers=env["alice_headers"],
    )
    assert get_res_after.status_code == 200
    res = get_res_after.json()
    assert res["score_percentage"] == 100.0
    assert res["passed"] is True


def test_practical_exercise_submission_and_event(scoring_env):
    """Verifies practical exercise submission and rubric response."""
    env = scoring_env
    client = env["client"]
    course_id = env["course_id"]
    lesson_id = env["lesson_id"]

    sub_payload = {
        "lesson_id": lesson_id,
        "submission_text": "{\n  \"Version\": \"2012-10-17\",\n  \"Statement\": [{\"Effect\": \"Allow\", \"Action\": \"s3:GetObject\", \"Resource\": \"arn:aws:s3:::finance-reports/*\"}]\n}",
        "repository_url": "https://github.com/example/iam-policy",
        "notes": "Verified against IAM policy simulator.",
    }

    resp = client.post(
        f"/api/v1/courses/{course_id}/lessons/{lesson_id}/exercise/submit",
        headers=env["alice_headers"],
        json=sub_payload,
    )
    assert resp.status_code == 200, resp.text
    res = resp.json()
    assert res["status"] == "SUBMITTED"
    assert len(res["rubric_criteria"]) == 2
    assert "received successfully" in res["feedback_message"]

    # Verify event in DB
    with Session(env["engine"]) as session:
        events = session.query(LearnerEvent).filter_by(
            user_id=env["alice_id"],
            lesson_id=lesson_id,
            event_type="EXERCISE_SUBMITTED",
        ).all()
        assert len(events) == 1
        assert "finance-reports" in events[0].payload["submission_text"]


def test_course_concept_mastery_api(scoring_env):
    """Verifies GET /courses/{id}/mastery retrieves all course concepts and mastery states."""
    env = scoring_env
    client = env["client"]
    course_id = env["course_id"]
    lesson_id = env["lesson_id"]
    questions = env["questions"]

    # Submit passing quiz
    client.post(
        f"/api/v1/courses/{course_id}/lessons/{lesson_id}/quiz/submit",
        headers=env["alice_headers"],
        json={"lesson_id": lesson_id, "answers": {q["id"]: q["correct"] for q in questions}},
    )

    resp = client.get(f"/api/v1/courses/{course_id}/mastery", headers=env["alice_headers"])
    assert resp.status_code == 200
    mastery_list = resp.json()
    assert len(mastery_list) == 1
    assert mastery_list[0]["concept_name"] == "Cloud IAM Governance"
    assert mastery_list[0]["score_percentage"] == 100.0
    assert mastery_list[0]["needs_revision"] is False


def test_lesson_events_api(scoring_env):
    """Verifies GET /events/lesson/{lesson_id} queries lesson-specific event audit log."""
    env = scoring_env
    client = env["client"]
    course_id = env["course_id"]
    lesson_id = env["lesson_id"]

    # Ingest video watched
    client.post(
        "/api/v1/events",
        headers=env["alice_headers"],
        json={
            "course_id": course_id,
            "lesson_id": lesson_id,
            "event_type": "VIDEO_WATCHED",
            "payload": {"completed": True, "seconds_watched": 60, "total_duration": 60},
        },
    )

    resp = client.get(f"/api/v1/events/lesson/{lesson_id}", headers=env["alice_headers"])
    assert resp.status_code == 200
    events = resp.json()
    assert len(events) >= 1
    assert events[0]["event_type"] == "VIDEO_WATCHED"


def test_multi_tenant_isolation_on_scoring_endpoints(scoring_env):
    """Verifies foreign users (Bob) cannot submit or access Alice's course assessments."""
    env = scoring_env
    client = env["client"]
    course_id = env["course_id"]
    lesson_id = env["lesson_id"]
    questions = env["questions"]

    # Bob attempts quiz submission on Alice's course -> 404
    bob_sub = client.post(
        f"/api/v1/courses/{course_id}/lessons/{lesson_id}/quiz/submit",
        headers=env["bob_headers"],
        json={"lesson_id": lesson_id, "answers": {q["id"]: q["correct"] for q in questions}},
    )
    assert bob_sub.status_code == 404

    # Bob attempts exercise submission on Alice's course -> 404
    bob_ex = client.post(
        f"/api/v1/courses/{course_id}/lessons/{lesson_id}/exercise/submit",
        headers=env["bob_headers"],
        json={"lesson_id": lesson_id, "submission_text": "A valid submission text for exercise"},
    )
    assert bob_ex.status_code == 404

    # Bob attempts reading mastery on Alice's course -> 404
    bob_mas = client.get(f"/api/v1/courses/{course_id}/mastery", headers=env["bob_headers"])
    assert bob_mas.status_code == 404

    # Bob attempts querying lesson events for Alice's lesson -> 404
    bob_events = client.get(f"/api/v1/events/lesson/{lesson_id}", headers=env["bob_headers"])
    assert bob_events.status_code == 404

