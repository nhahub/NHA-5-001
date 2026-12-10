"""
Eduvance AI - Assessment Pipeline Workflow Controller Integration Tests
WBS 5.1 - Assessment Generation & Workflow Orchestration Verification

Tests:
- Generation of grounded assessment packages from actual approved course lessons
- WorkflowController status tracking and task lifecycle (PENDING -> RUNNING -> COMPLETED)
- Bounded retry policy on failure (max 2 retries)
- Persistence of Quiz, QuizQuestion, and PracticalExercise models with full provenance
- Verification that course status remains APPROVED (never prematurely marked ACTIVE)
- REST API endpoint authentication, isolation, and assessment retrieval
- Compatibility with EventService.ingest_event for learner quiz attempts

Owner: Member 3 (Generative Media and Assessment Engineer)
"""

from pathlib import Path
from uuid import UUID, uuid4
from unittest.mock import MagicMock

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from AI_Modules.Assessment.pipeline import AssessmentGenerationPipeline
from Backend.core.config import Settings
from Backend.main import create_app
from Backend.services.event_service import EventService
from Backend.services.storage_service import StorageService
from Backend.services.workflow_controller import WorkflowController
from Database.models.all_models import (
    Base,
    Concept,
    ContentChunk,
    Course,
    Document,
    LearnerEvent,
    Lesson,
    Module,
    PracticalExercise,
    Quiz,
    QuizQuestion,
    User,
    WorkflowTask,
)


@pytest.fixture
def assessment_workflow_env(tmp_path):
    """Sets up an in-memory SQLite database and test environment."""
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
    settings = Settings(_env_file=None, SECRET_KEY="test-only-assessment-workflow-key-" * 3, STORAGE_DIR=str(storage_dir))

    with TestClient(create_app(engine, settings, storage=storage)) as client:
        # Register User (Alice)
        alice_cred = {"email": "alice@example.com", "password": "valid-test-password"}
        reg_alice = client.post("/api/v1/auth/register", json={**alice_cred, "full_name": "Alice"})
        login_alice = client.post("/api/v1/auth/login", json=alice_cred)
        alice_token = login_alice.json()["access_token"]
        alice_headers = {"Authorization": f"Bearer {alice_token}"}
        alice_id = reg_alice.json()["id"]

        # Register User (Bob)
        bob_cred = {"email": "bob@example.com", "password": "valid-test-password"}
        reg_bob = client.post("/api/v1/auth/register", json={**bob_cred, "full_name": "Bob"})
        login_bob = client.post("/api/v1/auth/login", json=bob_cred)
        bob_token = login_bob.json()["access_token"]
        bob_headers = {"Authorization": f"Bearer {bob_token}"}
        bob_id = reg_bob.json()["id"]

        # Seed approved course for Alice directly in DB
        with Session(engine) as session:
            course = Course(
                id=str(uuid4()),
                user_id=alice_id,
                title="Distributed Systems Engineering",
                domain="Computer Science",
                status="APPROVED",
            )
            session.add(course)
            session.flush()

            doc = Document(
                id=str(uuid4()),
                course_id=course.id,
                filename="consensus.pdf",
                file_path="mock/consensus.pdf",
                file_hash_sha256="1" * 64,
                page_count=6,
                file_size_bytes=16384,
                upload_status="EXTRACTED",
            )
            session.add(doc)
            session.flush()

            chunk1 = ContentChunk(
                id=str(uuid4()),
                document_id=doc.id,
                chunk_index=0,
                page_number=1,
                text_content=(
                    "The Raft consensus algorithm decomposes consensus into leader election, log replication, "
                    "and safety. A node operates as either Leader, Follower, or Candidate."
                ),
                token_count=35,
                metadata_json={"section_header": "Raft Overview"},
            )
            chunk2 = ContentChunk(
                id=str(uuid4()),
                document_id=doc.id,
                chunk_index=1,
                page_number=2,
                text_content=(
                    "Log replication ensures state machine consistency across distributed replicas. "
                    "The leader receives client commands, appends them to its local log, and broadcasts AppendEntries RPCs."
                ),
                token_count=38,
                metadata_json={"section_header": "Log Replication Mechanics"},
            )
            session.add_all([chunk1, chunk2])
            session.flush()

            concept = Concept(
                id=str(uuid4()),
                course_id=course.id,
                name="Raft Consensus Algorithm",
                description="Leader-based distributed consensus protocol guaranteeing state machine safety.",
                difficulty="ADVANCED",
                prerequisite_concept_ids=[],
                source_chunk_ids=[chunk1.id, chunk2.id],
            )
            session.add(concept)
            session.flush()

            module = Module(
                id=str(uuid4()),
                course_id=course.id,
                title="Module 1: Distributed Consensus Protocols",
                sequence_order=1,
            )
            session.add(module)
            session.flush()

            lesson1 = Lesson(
                id=str(uuid4()),
                module_id=module.id,
                title="Leader Election and Term Transitions",
                sequence_order=1,
                learning_objectives=[
                    "Analyze the leader election state transitions.",
                    "Evaluate heartbeat timeouts in split-brain prevention.",
                ],
                target_concept_ids=[concept.id],
                source_chunk_ids=[chunk1.id, chunk2.id],
            )
            lesson2 = Lesson(
                id=str(uuid4()),
                module_id=module.id,
                title="Log Replication and Commit Rules",
                sequence_order=2,
                learning_objectives=[
                    "Implement the AppendEntries remote procedure call.",
                    "Verify log match invariants across distributed replicas.",
                ],
                target_concept_ids=[concept.id],
                source_chunk_ids=[chunk1.id, chunk2.id],
            )
            session.add_all([lesson1, lesson2])
            session.commit()

            course_id = course.id
            lesson1_id = lesson1.id
            lesson2_id = lesson2.id
            concept_id = concept.id

        yield {
            "client": client,
            "engine": engine,
            "storage": storage,
            "alice_headers": alice_headers,
            "bob_headers": bob_headers,
            "alice_id": alice_id,
            "bob_id": bob_id,
            "course_id": course_id,
            "lesson1_id": lesson1_id,
            "lesson2_id": lesson2_id,
            "concept_id": concept_id,
        }


def test_assessment_generation_requires_approved_course(assessment_workflow_env):
    """Verifies that attempting to generate assessments on a non-approved course is rejected with HTTP 400."""
    env = assessment_workflow_env
    client = env["client"]
    course_id = env["course_id"]

    # Demote course to DRAFT
    with Session(env["engine"]) as session:
        course = session.get(Course, course_id)
        course.status = "DRAFT"
        session.commit()

    resp = client.post(
        f"/api/v1/courses/{course_id}/generate-assessments",
        headers=env["alice_headers"],
    )
    assert resp.status_code == 400
    assert "Course must be in APPROVED status" in resp.json()["detail"]


def test_assessment_generation_course_wide_success(assessment_workflow_env):
    """
    Verifies full course-wide assessment generation across all lessons:
    - Generates grounded QuizSpec and PracticalExerciseSpec per lesson.
    - Persists Quiz, QuizQuestion, and PracticalExercise in database.
    - Preserves APPROVED course status (does not mark ACTIVE).
    - Records COMPLETED WorkflowTask.
    """
    env = assessment_workflow_env
    client = env["client"]
    course_id = env["course_id"]
    lesson1_id = env["lesson1_id"]
    lesson2_id = env["lesson2_id"]

    resp = client.post(
        f"/api/v1/courses/{course_id}/generate-assessments?num_questions=5&passing_score=75",
        headers=env["alice_headers"],
    )
    assert resp.status_code == 200, resp.text
    packages = resp.json()
    assert len(packages) == 2

    for pkg in packages:
        assert "quiz" in pkg
        assert "practical_exercise" in pkg
        quiz = pkg["quiz"]
        exercise = pkg["practical_exercise"]

        assert quiz["passing_score_percentage"] == 75
        assert len(quiz["questions"]) == 5

        # Check question structure and citation grounding
        for q in quiz["questions"]:
            assert q["question_number"] >= 1
            assert q["question_type"] in ["MCQ", "TRUE_FALSE"]
            assert len(q["options"]) in [2, 4]
            assert q["correct_answer"] in q["options"]
            assert len(q["explanation"]) > 10
            assert q["target_concept_id"] is not None
            assert q["source_chunk_id"] is not None

        # Check exercise structure and rubric
        assert len(exercise["prompt"]) > 20
        assert len(exercise["deliverable_description"]) > 10
        assert len(exercise["rubric_criteria"]) >= 2
        total_pts = sum(c["points"] for c in exercise["rubric_criteria"])
        assert total_pts == 100

    # Verify Database Persistence
    with Session(env["engine"]) as session:
        quizzes = session.query(Quiz).all()
        assert len(quizzes) == 2

        questions = session.query(QuizQuestion).all()
        assert len(questions) == 10

        exercises = session.query(PracticalExercise).all()
        assert len(exercises) == 2

        # Verify Workflow Task
        task = session.query(WorkflowTask).filter_by(
            course_id=course_id,
            task_type="ASSESSMENT_GENERATION",
        ).first()
        assert task is not None
        assert task.status == "COMPLETED"
        assert task.started_at is not None
        assert task.completed_at is not None
        assert task.retry_count == 0

        # INVARIANT: Course status must remain APPROVED
        course = session.get(Course, course_id)
        assert course.status == "APPROVED"


def test_assessment_generation_single_lesson_success(assessment_workflow_env):
    """Verifies targeted assessment generation for a single lesson."""
    env = assessment_workflow_env
    client = env["client"]
    course_id = env["course_id"]
    lesson1_id = env["lesson1_id"]

    resp = client.post(
        f"/api/v1/courses/{course_id}/generate-assessments?lesson_id={lesson1_id}&num_questions=4",
        headers=env["alice_headers"],
    )
    assert resp.status_code == 200, resp.text
    packages = resp.json()
    assert len(packages) == 1
    assert packages[0]["lesson_id"] == lesson1_id
    assert len(packages[0]["quiz"]["questions"]) == 4

    with Session(env["engine"]) as session:
        task = session.query(WorkflowTask).filter_by(
            course_id=course_id,
            task_type=f"ASSESSMENT_GENERATION_{lesson1_id}".upper(),
        ).first()
        assert task is not None
        assert task.status == "COMPLETED"


def test_assessment_retrieval_endpoints(assessment_workflow_env):
    """Verifies GET /assessment, GET /quiz, and GET /exercise endpoints."""
    env = assessment_workflow_env
    client = env["client"]
    course_id = env["course_id"]
    lesson1_id = env["lesson1_id"]

    # Before generation: returns 404
    get_pkg = client.get(
        f"/api/v1/courses/{course_id}/lessons/{lesson1_id}/assessment",
        headers=env["alice_headers"],
    )
    assert get_pkg.status_code == 404

    # Generate
    client.post(
        f"/api/v1/courses/{course_id}/generate-assessments?lesson_id={lesson1_id}",
        headers=env["alice_headers"],
    )

    # After generation: GET /assessment
    resp_pkg = client.get(
        f"/api/v1/courses/{course_id}/lessons/{lesson1_id}/assessment",
        headers=env["alice_headers"],
    )
    assert resp_pkg.status_code == 200
    assert resp_pkg.json()["lesson_id"] == lesson1_id

    # GET /quiz
    resp_quiz = client.get(
        f"/api/v1/courses/{course_id}/lessons/{lesson1_id}/quiz",
        headers=env["alice_headers"],
    )
    assert resp_quiz.status_code == 200
    assert len(resp_quiz.json()["questions"]) >= 4

    # GET /exercise
    resp_ex = client.get(
        f"/api/v1/courses/{course_id}/lessons/{lesson1_id}/exercise",
        headers=env["alice_headers"],
    )
    assert resp_ex.status_code == 200
    assert len(resp_ex.json()["rubric_criteria"]) >= 2


def test_assessment_multi_tenant_isolation(assessment_workflow_env):
    """Verifies that non-owning users cannot generate or access assessments for foreign courses."""
    env = assessment_workflow_env
    client = env["client"]
    course_id = env["course_id"]
    lesson1_id = env["lesson1_id"]

    # Alice generates assessment
    client.post(
        f"/api/v1/courses/{course_id}/generate-assessments?lesson_id={lesson1_id}",
        headers=env["alice_headers"],
    )

    # Bob attempts generation -> 404
    bob_gen = client.post(
        f"/api/v1/courses/{course_id}/generate-assessments",
        headers=env["bob_headers"],
    )
    assert bob_gen.status_code == 404

    # Bob attempts retrieval -> 404
    bob_get = client.get(
        f"/api/v1/courses/{course_id}/lessons/{lesson1_id}/assessment",
        headers=env["bob_headers"],
    )
    assert bob_get.status_code == 404


def test_assessment_retry_and_failure_policy(assessment_workflow_env):
    """
    Verifies that WorkflowController executes bounded retries (max 2 retries)
    upon assessment generation failures.
    """
    env = assessment_workflow_env
    course_id = env["course_id"]
    lesson1_id = env["lesson1_id"]

    failing_pipeline = MagicMock(spec=AssessmentGenerationPipeline)
    failing_pipeline.process_lesson_assessment.side_effect = RuntimeError("Synthetic LLM assessment synthesis fault")

    controller = WorkflowController()
    with Session(env["engine"]) as session:
        with pytest.raises(RuntimeError, match="Assessment generation failed after 3 attempts"):
            controller.run_assessment_generation(
                session=session,
                course_id=UUID(course_id),
                lesson_id=UUID(lesson1_id),
                assessment_pipeline=failing_pipeline,
            )

        # Verify task is FAILED and retry_count reached MAX_RETRIES + 1 (3 attempts)
        task = session.query(WorkflowTask).filter_by(
            course_id=course_id,
            task_type=f"ASSESSMENT_GENERATION_{lesson1_id}".upper(),
        ).first()
        assert task is not None
        assert task.status == "FAILED"
        assert task.retry_count == 3
        assert "Synthetic LLM assessment synthesis fault" in task.error_log


def test_event_service_compatibility_with_generated_quiz(assessment_workflow_env):
    """
    Verifies that quizzes generated by WBS 5.1 seamlessly integrate with EventService.ingest_event:
    - Concept boundary check (cid in lesson.target_concept_ids) succeeds.
    - Server-side scoring computes 100% when all correct answers provided.
    - LearnerEvent audit log entry is recorded with pass status.
    """
    env = assessment_workflow_env
    client = env["client"]
    course_id = env["course_id"]
    lesson1_id = env["lesson1_id"]
    alice_id = env["alice_id"]

    # Generate assessment
    resp = client.post(
        f"/api/v1/courses/{course_id}/generate-assessments?lesson_id={lesson1_id}",
        headers=env["alice_headers"],
    )
    assert resp.status_code == 200
    pkg = resp.json()[0]
    quiz_data = pkg["quiz"]

    # Prepare perfect answers
    answers = {q["id"]: q["correct_answer"] for q in quiz_data["questions"]}

    with Session(env["engine"]) as session:
        from Backend.core.progress_schemas import LearnerEventCreate
        event_service = EventService()
        event_input = LearnerEventCreate(
            course_id=UUID(course_id),
            lesson_id=UUID(lesson1_id),
            event_type="QUIZ_ATTEMPT",
            payload={"answers": answers},
        )
        created_event = event_service.ingest_event(
            session=session,
            user_id=UUID(alice_id),
            event_data=event_input,
        )
        session.commit()

        assert created_event.payload["score_percentage"] == 100.0
        assert created_event.payload["passed"] is True
        assert len(created_event.payload["concept_scores"]) > 0

        # Audit log in database
        db_event = session.get(LearnerEvent, created_event.id)
        assert db_event is not None
        assert db_event.event_type == "QUIZ_ATTEMPT"
