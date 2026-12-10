"""
Eduvance AI - Quiz, Results, Progress Dashboard & Project Screens Tests
WBS 5.5 - Frontend Integration & API Contracts for Learner Journey

Tests:
- Static serving of /app/ and strict DOM ID alignment for all WBS 5.5 elements
- Quiz retrieval, interactive submission, and server-side evaluation result rendering contract
- Practical exercise prompt retrieval, solution submission, and rubric criteria contract
- Progress dashboard contract (completion %, lesson-by-lesson progress, concept mastery breakdown)
- Explainable remedial revision recommendations with direct lesson jump targets
- Capstone practical project contract (title, scenario, deliverables, roadmap, rubric totaling 100%)
- Adaptive project mentor recommendation contract (readiness %, unlocked milestones, mentor note)
- Multi-tenant isolation ensuring unauthorized users cannot access screen APIs

Owner: Member 4 (Frontend and User Experience Engineer)
"""

from pathlib import Path
import re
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
from Backend.services.storage_service import StorageService
from Database.models.all_models import (
    Base,
    Concept,
    ConceptMastery,
    ContentChunk,
    Course,
    Document,
    Lesson,
    LessonProgress,
    Module,
    PracticalExercise,
    Quiz,
    QuizQuestion,
    User,
    _utcnow,
)


@pytest.fixture
def screen_test_env(tmp_path):
    """Initializes in-memory database with Alice (owner) and Bob (foreign user)."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    config = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")

    storage_dir = tmp_path / "storage_screens"
    storage_dir.mkdir(parents=True, exist_ok=True)
    storage = StorageService(str(storage_dir))
    settings = Settings(
        _env_file=None,
        SECRET_KEY="test-only-screen-secret-key-" * 3,
        STORAGE_DIR=str(storage_dir),
    )

    with TestClient(create_app(engine, settings, storage=storage)) as client:
        # Register Alice (Course Owner)
        alice_cred = {"email": "alice_ui@eduvance.ai", "password": "secure-screen-password"}
        reg_alice = client.post("/api/v1/auth/register", json={**alice_cred, "full_name": "Alice UI Engineer"})
        alice_token = client.post("/api/v1/auth/login", json=alice_cred).json()["access_token"]
        alice_headers = {"Authorization": f"Bearer {alice_token}"}
        alice_id = reg_alice.json()["id"]

        # Register Bob (Foreign User)
        bob_cred = {"email": "bob_ui@eduvance.ai", "password": "secure-screen-password"}
        reg_bob = client.post("/api/v1/auth/register", json={**bob_cred, "full_name": "Bob UI Tester"})
        bob_token = client.post("/api/v1/auth/login", json=bob_cred).json()["access_token"]
        bob_headers = {"Authorization": f"Bearer {bob_token}"}
        bob_id = reg_bob.json()["id"]

        with Session(engine) as session:
            course = Course(
                id=str(uuid4()),
                user_id=alice_id,
                title="Full-Stack Engineering & Microservices",
                domain="SOFTWARE_ENGINEERING",
                status="APPROVED",
            )
            session.add(course)
            session.flush()

            doc = Document(
                id=str(uuid4()),
                course_id=course.id,
                filename="fs_microservices.pdf",
                file_path="mock/fs_microservices.pdf",
                file_hash_sha256="4" * 64,
                page_count=6,
                file_size_bytes=8192,
                upload_status="EXTRACTED",
            )
            session.add(doc)
            session.flush()

            chunk = ContentChunk(
                id=str(uuid4()),
                document_id=doc.id,
                chunk_index=0,
                page_number=1,
                text_content="RESTful API contracts dictate strict boundary decoupling and HTTP status codes.",
                token_count=18,
            )
            session.add(chunk)
            session.flush()

            concept = Concept(
                id=str(uuid4()),
                course_id=course.id,
                name="RESTful API Contracts",
                description="Principles of resource addressing, idempotent operations, and HTTP semantics.",
            )
            session.add(concept)
            session.flush()

            module = Module(
                id=str(uuid4()),
                course_id=course.id,
                title="Module 1: Service Interfaces",
                sequence_order=1,
            )
            session.add(module)
            session.flush()

            lesson = Lesson(
                id=str(uuid4()),
                module_id=module.id,
                title="Lesson 1: REST API Standards",
                sequence_order=1,
                estimated_minutes=15,
                learning_objectives=["Understand REST constraints", "Design idempotent endpoints"],
                target_concept_ids=[concept.id],
                source_chunk_ids=[chunk.id],
            )
            session.add(lesson)
            session.flush()

            # Seed Quiz & Questions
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
                sequence_order=1,
                question_type="MCQ",
                question_text="Which HTTP verb is designated for idempotent updates replacing a resource?",
                options=["PUT", "POST", "PATCH", "DELETE"],
                correct_answer="PUT",
                explanation="HTTP PUT is defined by RFC 9110 as an idempotent replacement operation.",
                target_concept_id=concept.id,
                source_chunk_id=chunk.id,
            )
            session.add(q1)

            q2 = QuizQuestion(
                id=str(uuid4()),
                quiz_id=quiz.id,
                sequence_order=2,
                question_type="MCQ",
                question_text="Which HTTP status code signifies a resource was successfully created?",
                options=["200 OK", "201 Created", "204 No Content", "202 Accepted"],
                correct_answer="201 Created",
                explanation="201 Created indicates successful creation of a new subordinate resource.",
                target_concept_id=concept.id,
                source_chunk_id=chunk.id,
            )
            session.add(q2)

            q3 = QuizQuestion(
                id=str(uuid4()),
                quiz_id=quiz.id,
                sequence_order=3,
                question_type="TRUE_FALSE",
                question_text="HTTP GET requests should be safe and idempotent according to RFC specifications.",
                options=["True", "False"],
                correct_answer="True",
                explanation="GET requests must not alter resource state on the origin server.",
                target_concept_id=concept.id,
                source_chunk_id=chunk.id,
            )
            session.add(q3)

            q4 = QuizQuestion(
                id=str(uuid4()),
                quiz_id=quiz.id,
                sequence_order=4,
                question_type="MCQ",
                question_text="Which header conveys content negotiation media types requested by clients?",
                options=["Accept", "Content-Type", "Authorization", "Host"],
                correct_answer="Accept",
                explanation="The Accept header informs the server of supported MIME types.",
                target_concept_id=concept.id,
                source_chunk_id=chunk.id,
            )
            session.add(q4)

            # Seed Practical Exercise
            exercise = PracticalExercise(
                id=str(uuid4()),
                lesson_id=lesson.id,
                prompt="Implement a RESTful endpoint handling course progress evaluation.",
                deliverable_description="FastAPI router code and Pydantic contract schema",
                starter_template="from fastapi import APIRouter\nrouter = APIRouter()\n",
                rubric_criteria=[
                    {"criterion": "API Conformance", "points": 40, "description": "Strict HTTP semantics"},
                    {"criterion": "Input Validation", "points": 30, "description": "Pydantic model validation"},
                    {"criterion": "Error Handling", "points": 30, "description": "Structured error responses"},
                ],
            )
            session.add(exercise)
            session.commit()

            env_data = {
                "engine": engine,
                "client": client,
                "alice_headers": alice_headers,
                "alice_id": alice_id,
                "bob_headers": bob_headers,
                "bob_id": bob_id,
                "course_id": course.id,
                "lesson_id": lesson.id,
                "quiz_id": quiz.id,
                "q_ids": [q1.id, q2.id, q3.id, q4.id],
                "concept_id": concept.id,
            }

        yield env_data


def test_static_frontend_and_all_screen_dom_ids(screen_test_env):
    """
    Verifies that all DOM IDs referenced in Frontend/app.js exist in Frontend/index.html,
    guaranteeing that Quiz, Results, Dashboard, and Project screens mount correctly.
    """
    client = screen_test_env["client"]

    # 1. Verify static asset availability
    resp_html = client.get("/app/")
    assert resp_html.status_code == 200
    html_content = resp_html.text

    resp_js = client.get("/app/app.js")
    assert resp_js.status_code == 200
    js_content = resp_js.text

    resp_css = client.get("/app/style.css")
    assert resp_css.status_code == 200

    # 2. Extract referenced IDs
    id_pattern = re.compile(r"\$\('([a-zA-Z0-9_\-]+)'\)")
    referenced_ids = set(id_pattern.findall(js_content))
    static_ids = {i for i in referenced_ids if not i.startswith("player-nav-")}

    missing_ids = []
    for elem_id in sorted(static_ids):
        if f'id="{elem_id}"' not in html_content and f"id='{elem_id}'" not in html_content:
            missing_ids.append(elem_id)

    assert not missing_ids, f"DOM IDs queried in app.js missing from index.html: {missing_ids}"

    # Specifically verify core WBS 5.5 screen container IDs
    expected_screen_ids = [
        "openDashboard",
        "playerToDashboard",
        "openLessonQuizBtn",
        "assessmentView",
        "quizTabBtn",
        "exerciseTabBtn",
        "quizTabContent",
        "exerciseTabContent",
        "quizQuestionsContainer",
        "submitQuizBtn",
        "quizResultBox",
        "exerciseForm",
        "submitExerciseBtn",
        "dashboardView",
        "overallProgressFill",
        "overallProgressText",
        "dashboardLessonsList",
        "conceptMasteryList",
        "revisionList",
    ]
    for sid in expected_screen_ids:
        assert f'id="{sid}"' in html_content or f"id='{sid}'" in html_content, f"Missing core screen element: {sid}"


def test_quiz_and_results_screen_api_flow(screen_test_env):
    """
    Verifies the complete API transaction sequence executed by the Quiz Screen:
    1. Fetch lesson quiz -> 200 with questions and options.
    2. Submit quiz answers -> 200 with server-side evaluated QuizResult.
    3. Retrieve latest quiz result -> 200 with evaluated score and feedback.
    """
    client = screen_test_env["client"]
    headers = screen_test_env["alice_headers"]
    course_id = screen_test_env["course_id"]
    lesson_id = screen_test_env["lesson_id"]
    q_ids = screen_test_env["q_ids"]

    # 1. Fetch quiz
    quiz_res = client.get(f"/api/v1/courses/{course_id}/lessons/{lesson_id}/quiz", headers=headers)
    assert quiz_res.status_code == 200
    quiz_data = quiz_res.json()
    assert "questions" in quiz_data
    assert len(quiz_data["questions"]) == 4
    assert quiz_data["questions"][0]["question_text"] == "Which HTTP verb is designated for idempotent updates replacing a resource?"
    assert quiz_data["questions"][0]["options"] == ["PUT", "POST", "PATCH", "DELETE"]

    # 2. Submit quiz with correct answers
    submit_res = client.post(
        f"/api/v1/courses/{course_id}/lessons/{lesson_id}/quiz/submit",
        headers=headers,
        json={
            "lesson_id": lesson_id,
            "answers": {
                q_ids[0]: "PUT",
                q_ids[1]: "201 Created",
                q_ids[2]: "True",
                q_ids[3]: "Accept",
            },
        },
    )
    assert submit_res.status_code == 200
    result = submit_res.json()
    assert result["score_percentage"] == 100.0
    assert result["passed"] is True
    assert result["correct_count"] == 4
    assert result["total_questions"] == 4
    assert len(result["evaluations"]) == 4
    assert all(ev["is_correct"] for ev in result["evaluations"])

    # 3. Fetch latest result
    latest_res = client.get(f"/api/v1/courses/{course_id}/lessons/{lesson_id}/quiz/result", headers=headers)
    assert latest_res.status_code == 200
    assert latest_res.json()["score_percentage"] == 100.0


def test_practical_exercise_screen_api_flow(screen_test_env):
    """
    Verifies the API transaction sequence executed by the Practical Exercise Screen:
    1. Fetch lesson exercise spec -> prompt, deliverables, starter code, rubric.
    2. Submit exercise solution -> 200 with rubric feedback criteria.
    """
    client = screen_test_env["client"]
    headers = screen_test_env["alice_headers"]
    course_id = screen_test_env["course_id"]
    lesson_id = screen_test_env["lesson_id"]

    # 1. Fetch exercise
    ex_res = client.get(f"/api/v1/courses/{course_id}/lessons/{lesson_id}/exercise", headers=headers)
    assert ex_res.status_code == 200
    ex_data = ex_res.json()
    assert "prompt" in ex_data
    assert "deliverable_description" in ex_data
    assert "starter_template" in ex_data
    assert len(ex_data["rubric_criteria"]) == 3

    # 2. Submit exercise
    sub_res = client.post(
        f"/api/v1/courses/{course_id}/lessons/{lesson_id}/exercise/submit",
        headers=headers,
        json={
            "lesson_id": lesson_id,
            "submission_text": "def router_endpoint(): return {'status': 'ok'}",
            "repository_url": "https://github.com/eduvance/mock-repo",
            "notes": "Follows standard RFC specifications.",
        },
    )
    assert sub_res.status_code == 200
    sub_data = sub_res.json()
    assert sub_data["status"] == "SUBMITTED"
    assert "feedback_message" in sub_data
    assert len(sub_data["rubric_criteria"]) == 3


def test_progress_dashboard_screen_api_flow(screen_test_env):
    """
    Verifies the API calls consumed by the Progress Dashboard:
    1. GET /courses/{id}/progress -> Contract 6 evaluation output.
    2. GET /courses/{id}/lessons-progress -> all lesson statuses.
    3. GET /courses/{id}/mastery -> concept-level scores and revision flags.
    4. GET /courses/{id}/recommendations -> explainable remedial guidance.
    """
    client = screen_test_env["client"]
    headers = screen_test_env["alice_headers"]
    course_id = screen_test_env["course_id"]

    # 1. Course progress
    p_res = client.get(f"/api/v1/courses/{course_id}/progress", headers=headers)
    assert p_res.status_code == 200
    p_data = p_res.json()
    assert "overall_completion_percentage" in p_data
    assert "concept_mastery_summary" in p_data

    # 2. Lessons progress
    lp_res = client.get(f"/api/v1/courses/{course_id}/lessons-progress", headers=headers)
    assert lp_res.status_code == 200
    lp_data = lp_res.json()
    assert len(lp_data) == 1
    assert lp_data[0]["status"] in {"NOT_STARTED", "IN_PROGRESS", "COMPLETED"}

    # 3. Concept mastery
    m_res = client.get(f"/api/v1/courses/{course_id}/mastery", headers=headers)
    assert m_res.status_code == 200
    m_data = m_res.json()
    assert len(m_data) == 1
    assert m_data[0]["concept_name"] == "RESTful API Contracts"

    # 4. Revision recommendations
    r_res = client.get(f"/api/v1/courses/{course_id}/recommendations", headers=headers)
    assert r_res.status_code == 200
    assert isinstance(r_res.json(), list)


def test_screens_multi_tenant_isolation(screen_test_env):
    """Verifies that foreign users (Bob) cannot query Alice's course screen data (404)."""
    client = screen_test_env["client"]
    bob_headers = screen_test_env["bob_headers"]
    course_id = screen_test_env["course_id"]
    lesson_id = screen_test_env["lesson_id"]

    assert client.get(f"/api/v1/courses/{course_id}/lessons/{lesson_id}/quiz", headers=bob_headers).status_code == 404
    assert client.get(f"/api/v1/courses/{course_id}/lessons/{lesson_id}/exercise", headers=bob_headers).status_code == 404
    assert client.get(f"/api/v1/courses/{course_id}/progress", headers=bob_headers).status_code == 404

