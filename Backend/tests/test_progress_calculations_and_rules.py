"""
Eduvance AI - Progress Calculations & Revision Rules Tests
WBS 5.3 - Contract 6 Conformance, Prerequisite-Aware Rules & Progress APIs

Tests:
- Deterministic calculation of overall course completion percentage (0%, 25%, 50%, 100%, 0-lesson edge case)
- Concept mastery evaluation and passing threshold (>=70% passed, <70% needs revision)
- Unattempted concept handling (zero score, no false positive revision recommendation)
- Prerequisite-aware revision ranking (foundational concepts prioritized before dependent concepts)
- Severity-ranked recommendation sorting (lowest score / highest severity prioritized at equal depth)
- Lesson mapping fidelity (recommendation links to lesson declaring the target concept)
- Single-lesson progress query API lifecycle (NOT_STARTED -> IN_PROGRESS -> COMPLETED)
- Course-wide lessons progress query API
- Standalone remedial recommendations endpoint
- Multi-tenant boundary enforcement (foreign users receive 404)
- Non-existent lesson or cross-course lesson query rejection (404)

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
from Backend.core.progress_schemas import (
    LearnerEventCreate,
    LessonProgressResponse,
    ProgressEvaluationOutput,
    RecommendationItem,
)
from Backend.main import create_app
from Backend.services.event_service import EventService
from Backend.services.progress_engine import ProgressEngine
from Backend.services.storage_service import StorageService
from Database.models.all_models import (
    Base,
    Concept,
    ConceptMastery,
    Course,
    Lesson,
    LessonProgress,
    Module,
    User,
    _utcnow,
)


@pytest.fixture
def progress_env(tmp_path):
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
    settings = Settings(_env_file=None, SECRET_KEY="test-only-progress-api-key-" * 3, STORAGE_DIR=str(storage_dir))

    with TestClient(create_app(engine, settings, storage=storage)) as client:
        # Register Alice (Course Owner)
        alice_cred = {"email": "alice_prog@eduvance.ai", "password": "secure-password-123"}
        reg_alice = client.post("/api/v1/auth/register", json={**alice_cred, "full_name": "Alice Instructor"})
        login_alice = client.post("/api/v1/auth/login", json=alice_cred)
        alice_token = login_alice.json()["access_token"]
        alice_headers = {"Authorization": f"Bearer {alice_token}"}
        alice_id = reg_alice.json()["id"]

        # Register Bob (Foreign User)
        bob_cred = {"email": "bob_prog@eduvance.ai", "password": "secure-password-123"}
        reg_bob = client.post("/api/v1/auth/register", json={**bob_cred, "full_name": "Bob Learner"})
        login_bob = client.post("/api/v1/auth/login", json=bob_cred)
        bob_token = login_bob.json()["access_token"]
        bob_headers = {"Authorization": f"Bearer {bob_token}"}
        bob_id = reg_bob.json()["id"]

        # Seed course with module, 4 lessons, and 3 concepts (with prerequisite structure)
        with Session(engine) as session:
            course = Course(
                id=str(uuid4()),
                user_id=alice_id,
                title="Distributed Systems Foundations",
                domain="SOFTWARE_ENGINEERING",
                status="APPROVED",
            )
            session.add(course)
            session.flush()

            module = Module(
                id=str(uuid4()),
                course_id=course.id,
                title="Module 1: Consensus & Replication",
                sequence_order=1,
            )
            session.add(module)
            session.flush()

            # Concept A: Foundational prerequisite (Depth 0)
            concept_a = Concept(
                id=str(uuid4()),
                course_id=course.id,
                name="Network Partitions & CAP Theorem",
                description="Understanding network splits, consistency, and availability trade-offs.",
                prerequisite_concept_ids=[],
            )
            session.add(concept_a)
            session.flush()

            # Concept B: Dependent concept (Depth 1, depends on Concept A)
            concept_b = Concept(
                id=str(uuid4()),
                course_id=course.id,
                name="Raft Consensus Algorithm",
                description="Leader election, log replication, and safety guarantees in quorum protocols.",
                prerequisite_concept_ids=[concept_a.id],
            )
            session.add(concept_b)
            session.flush()

            # Concept C: Independent concept (Depth 0)
            concept_c = Concept(
                id=str(uuid4()),
                course_id=course.id,
                name="Vector Clocks & Causality",
                description="Causal ordering and event timestamps in asynchronous distributed systems.",
                prerequisite_concept_ids=[],
            )
            session.add(concept_c)
            session.flush()

            # 4 Lessons
            lesson_1 = Lesson(
                id=str(uuid4()),
                module_id=module.id,
                title="Lesson 1: Network Partitions & CAP",
                sequence_order=1,
                target_concept_ids=[concept_a.id],
            )
            lesson_2 = Lesson(
                id=str(uuid4()),
                module_id=module.id,
                title="Lesson 2: Raft Consensus Protocol",
                sequence_order=2,
                target_concept_ids=[concept_b.id],
            )
            lesson_3 = Lesson(
                id=str(uuid4()),
                module_id=module.id,
                title="Lesson 3: Vector Clocks & Event Ordering",
                sequence_order=3,
                target_concept_ids=[concept_c.id],
            )
            lesson_4 = Lesson(
                id=str(uuid4()),
                module_id=module.id,
                title="Lesson 4: Distributed System Synthesis",
                sequence_order=4,
                target_concept_ids=[concept_a.id, concept_b.id, concept_c.id],
            )
            session.add_all([lesson_1, lesson_2, lesson_3, lesson_4])
            session.commit()

            env_data = {
                "engine": engine,
                "client": client,
                "alice_headers": alice_headers,
                "alice_id": UUID(alice_id),
                "bob_headers": bob_headers,
                "bob_id": UUID(bob_id),
                "course_id": UUID(course.id),
                "module_id": UUID(module.id),
                "concept_a_id": UUID(concept_a.id),
                "concept_b_id": UUID(concept_b.id),
                "concept_c_id": UUID(concept_c.id),
                "lesson_1_id": UUID(lesson_1.id),
                "lesson_2_id": UUID(lesson_2.id),
                "lesson_3_id": UUID(lesson_3.id),
                "lesson_4_id": UUID(lesson_4.id),
            }

        yield env_data


# ══════════════════════════════════════════════════════════════════════
# UNIT & ENGINE TESTS
# ══════════════════════════════════════════════════════════════════════

def test_overall_completion_percentage_calculation(progress_env):
    """
    Verifies deterministic calculation of overall completion percentage:
    0% -> 25% -> 50% -> 100%.
    """
    engine = progress_env["engine"]
    progress_engine = ProgressEngine()
    user_id = progress_env["alice_id"]
    course_id = progress_env["course_id"]
    l1_id = str(progress_env["lesson_1_id"])
    l2_id = str(progress_env["lesson_2_id"])
    l3_id = str(progress_env["lesson_3_id"])
    l4_id = str(progress_env["lesson_4_id"])

    with Session(engine) as session:
        # Initial: 0 completed out of 4 -> 0.0%
        result = progress_engine.evaluate_course_progress(session, user_id, course_id)
        assert result.overall_completion_percentage == 0.0

        # Complete Lesson 1 via status='COMPLETED' -> 1/4 = 25.0%
        session.add(
            LessonProgress(
                user_id=str(user_id),
                lesson_id=l1_id,
                status="COMPLETED",
                video_completed=True,
                quiz_completed=True,
            )
        )
        session.commit()
        result = progress_engine.evaluate_course_progress(session, user_id, course_id)
        assert result.overall_completion_percentage == 25.0

        # Complete Lesson 2 via video_completed=True and quiz_completed=True -> 2/4 = 50.0%
        session.add(
            LessonProgress(
                user_id=str(user_id),
                lesson_id=l2_id,
                status="IN_PROGRESS",
                video_completed=True,
                quiz_completed=True,
            )
        )
        session.commit()
        result = progress_engine.evaluate_course_progress(session, user_id, course_id)
        assert result.overall_completion_percentage == 50.0

        # Complete Lesson 3 and Lesson 4 -> 4/4 = 100.0%
        session.add_all([
            LessonProgress(user_id=str(user_id), lesson_id=l3_id, status="COMPLETED", video_completed=True, quiz_completed=True),
            LessonProgress(user_id=str(user_id), lesson_id=l4_id, status="COMPLETED", video_completed=True, quiz_completed=True),
        ])
        session.commit()
        result = progress_engine.evaluate_course_progress(session, user_id, course_id)
        assert result.overall_completion_percentage == 100.0


def test_empty_course_completion_percentage(progress_env):
    """Verifies that a course with no lessons gracefully yields 0.0% completion."""
    engine = progress_env["engine"]
    progress_engine = ProgressEngine()
    user_id = progress_env["alice_id"]

    with Session(engine) as session:
        empty_course = Course(
            id=str(uuid4()),
            user_id=str(user_id),
            title="Empty Shell Course",
            domain="GENERAL",
            status="APPROVED",
        )
        session.add(empty_course)
        session.commit()

        result = progress_engine.evaluate_course_progress(session, user_id, UUID(empty_course.id))
        assert result.overall_completion_percentage == 0.0
        assert result.concept_mastery_summary == []
        assert result.recommendations == []


def test_concept_mastery_and_unattempted_concept_thresholds(progress_env):
    """
    Verifies that:
    - Mastered concept (>= 70%) has needs_revision=False.
    - Weak concept (< 70%) has needs_revision=True and generates recommendation.
    - Unattempted concept has score 0.0% and needs_revision=False (no false positive).
    """
    engine = progress_env["engine"]
    progress_engine = ProgressEngine()
    user_id = progress_env["alice_id"]
    course_id = progress_env["course_id"]
    ca_id = str(progress_env["concept_a_id"])
    cb_id = str(progress_env["concept_b_id"])
    # concept_c is intentionally unattempted

    with Session(engine) as session:
        # Concept A is mastered at 90.0%
        session.add(
            ConceptMastery(
                user_id=str(user_id),
                concept_id=ca_id,
                mastery_score=90.0,
                needs_revision=False,
                last_evaluated_at=_utcnow(),
            )
        )
        # Concept B failed at 45.0%
        session.add(
            ConceptMastery(
                user_id=str(user_id),
                concept_id=cb_id,
                mastery_score=45.0,
                needs_revision=True,
                last_evaluated_at=_utcnow(),
            )
        )
        session.commit()

        result = progress_engine.evaluate_course_progress(session, user_id, course_id)

        mastery_map = {str(item.concept_id): item for item in result.concept_mastery_summary}
        assert mastery_map[ca_id].score_percentage == 90.0
        assert mastery_map[ca_id].needs_revision is False

        assert mastery_map[cb_id].score_percentage == 45.0
        assert mastery_map[cb_id].needs_revision is True

        cc_id = str(progress_env["concept_c_id"])
        assert mastery_map[cc_id].score_percentage == 0.0
        assert mastery_map[cc_id].needs_revision is False  # Must not trigger false positive!

        # Exactly 1 recommendation produced (for Concept B)
        assert len(result.recommendations) == 1
        rec = result.recommendations[0]
        assert rec.trigger_concept == "Raft Consensus Algorithm"
        assert rec.trigger_quiz_score == 45.0
        assert rec.lesson_id == progress_env["lesson_2_id"]


def test_prerequisite_aware_recommendation_ranking(progress_env):
    """
    PEDAGOGICAL INVARIANT:
    Concept A (Foundations, depth 0) is a prerequisite for Concept B (Raft, depth 1).
    When BOTH fail (< 70%), Concept A MUST be recommended before Concept B,
    even if Concept B's score is lower (e.g. Concept A has 60%, Concept B has 20%).
    """
    engine = progress_env["engine"]
    progress_engine = ProgressEngine()
    user_id = progress_env["alice_id"]
    course_id = progress_env["course_id"]
    ca_id = str(progress_env["concept_a_id"])
    cb_id = str(progress_env["concept_b_id"])

    with Session(engine) as session:
        # Concept A: 60% (fails)
        session.add(
            ConceptMastery(
                user_id=str(user_id),
                concept_id=ca_id,
                mastery_score=60.0,
                needs_revision=True,
                last_evaluated_at=_utcnow(),
            )
        )
        # Concept B: 20% (worse score, but depends on Concept A)
        session.add(
            ConceptMastery(
                user_id=str(user_id),
                concept_id=cb_id,
                mastery_score=20.0,
                needs_revision=True,
                last_evaluated_at=_utcnow(),
            )
        )
        session.commit()

        result = progress_engine.evaluate_course_progress(session, user_id, course_id)

        assert len(result.recommendations) == 2
        rec_first = result.recommendations[0]
        rec_second = result.recommendations[1]

        # Concept A must come FIRST due to prerequisite hierarchy
        assert rec_first.trigger_concept == "Network Partitions & CAP Theorem"
        assert rec_first.trigger_quiz_score == 60.0
        assert "Foundational revision recommended" in rec_first.reason
        assert "prerequisite" in rec_first.reason

        # Concept B comes SECOND
        assert rec_second.trigger_concept == "Raft Consensus Algorithm"
        assert rec_second.trigger_quiz_score == 20.0
        assert "Remedial revision recommended" in rec_second.reason


def test_severity_ranked_recommendations_at_equal_depth(progress_env):
    """
    SEVERITY INVARIANT:
    When two concepts have equal prerequisite depth (neither depends on the other),
    the one with the lowest score (highest deficit) MUST be recommended first.
    """
    engine = progress_env["engine"]
    progress_engine = ProgressEngine()
    user_id = progress_env["alice_id"]
    course_id = progress_env["course_id"]
    ca_id = str(progress_env["concept_a_id"])
    cc_id = str(progress_env["concept_c_id"])

    with Session(engine) as session:
        # Concept A (depth 0): 65%
        session.add(
            ConceptMastery(
                user_id=str(user_id),
                concept_id=ca_id,
                mastery_score=65.0,
                needs_revision=True,
                last_evaluated_at=_utcnow(),
            )
        )
        # Concept C (depth 0): 25% (severe deficit)
        session.add(
            ConceptMastery(
                user_id=str(user_id),
                concept_id=cc_id,
                mastery_score=25.0,
                needs_revision=True,
                last_evaluated_at=_utcnow(),
            )
        )
        session.commit()

        result = progress_engine.evaluate_course_progress(session, user_id, course_id)

        assert len(result.recommendations) == 2
        # Concept C has lowest score (25.0% vs 65.0%), so it is prioritized
        assert result.recommendations[0].trigger_concept == "Vector Clocks & Causality"
        assert result.recommendations[0].trigger_quiz_score == 25.0

        assert result.recommendations[1].trigger_concept == "Network Partitions & CAP Theorem"
        assert result.recommendations[1].trigger_quiz_score == 65.0


# ══════════════════════════════════════════════════════════════════════
# REST API ENDPOINT TESTS
# ══════════════════════════════════════════════════════════════════════

def test_api_course_progress_contract_6(progress_env):
    """Tests GET /api/v1/courses/{course_id}/progress."""
    client = progress_env["client"]
    headers = progress_env["alice_headers"]
    course_id = progress_env["course_id"]

    response = client.get(f"/api/v1/courses/{course_id}/progress", headers=headers)
    assert response.status_code == 200
    data = response.json()

    assert data["course_id"] == str(course_id)
    assert data["user_id"] == str(progress_env["alice_id"])
    assert "overall_completion_percentage" in data
    assert len(data["concept_mastery_summary"]) == 3
    assert isinstance(data["recommendations"], list)


def test_api_course_recommendations_endpoint(progress_env):
    """Tests GET /api/v1/courses/{course_id}/recommendations."""
    client = progress_env["client"]
    headers = progress_env["alice_headers"]
    course_id = progress_env["course_id"]
    engine = progress_env["engine"]
    user_id = progress_env["alice_id"]
    cb_id = str(progress_env["concept_b_id"])

    # Seed failure on Concept B
    with Session(engine) as session:
        session.add(
            ConceptMastery(
                user_id=str(user_id),
                concept_id=cb_id,
                mastery_score=40.0,
                needs_revision=True,
                last_evaluated_at=_utcnow(),
            )
        )
        session.commit()

    response = client.get(f"/api/v1/courses/{course_id}/recommendations", headers=headers)
    assert response.status_code == 200
    recs = response.json()

    assert len(recs) == 1
    assert recs[0]["trigger_concept"] == "Raft Consensus Algorithm"
    assert recs[0]["trigger_quiz_score"] == 40.0
    assert recs[0]["lesson_id"] == str(progress_env["lesson_2_id"])
    assert len(recs[0]["reason"]) >= 15


def test_api_lesson_progress_lifecycle(progress_env):
    """
    Tests GET /api/v1/courses/{course_id}/lessons/{lesson_id}/progress
    across NOT_STARTED -> IN_PROGRESS -> COMPLETED lifecycle.
    """
    client = progress_env["client"]
    headers = progress_env["alice_headers"]
    course_id = progress_env["course_id"]
    lesson_id = progress_env["lesson_1_id"]

    # 1. Initial query: No progress record in DB -> returns NOT_STARTED
    res1 = client.get(f"/api/v1/courses/{course_id}/lessons/{lesson_id}/progress", headers=headers)
    assert res1.status_code == 200
    p1 = res1.json()
    assert p1["lesson_id"] == str(lesson_id)
    assert p1["status"] == "NOT_STARTED"
    assert p1["video_completed"] is False
    assert p1["quiz_completed"] is False

    # 2. Ingest VIDEO_WATCHED event -> updates status to IN_PROGRESS
    evt_res = client.post(
        "/api/v1/events",
        headers=headers,
        json={
            "course_id": str(course_id),
            "lesson_id": str(lesson_id),
            "event_type": "VIDEO_WATCHED",
            "payload": {"duration_watched_seconds": 120},
        },
    )
    assert evt_res.status_code == 201

    res2 = client.get(f"/api/v1/courses/{course_id}/lessons/{lesson_id}/progress", headers=headers)
    assert res2.status_code == 200
    p2 = res2.json()
    assert p2["status"] == "IN_PROGRESS"
    assert p2["video_completed"] is True
    assert p2["quiz_completed"] is False

    # 3. Simulate quiz passing in DB -> updates status to COMPLETED
    engine = progress_env["engine"]
    with Session(engine) as session:
        lp = session.query(LessonProgress).filter(
            LessonProgress.user_id == str(progress_env["alice_id"]),
            LessonProgress.lesson_id == str(lesson_id),
        ).first()
        lp.quiz_completed = True
        lp.status = "COMPLETED"
        session.commit()

    res3 = client.get(f"/api/v1/courses/{course_id}/lessons/{lesson_id}/progress", headers=headers)
    assert res3.status_code == 200
    p3 = res3.json()
    assert p3["status"] == "COMPLETED"
    assert p3["video_completed"] is True
    assert p3["quiz_completed"] is True


def test_api_course_lessons_progress(progress_env):
    """Tests GET /api/v1/courses/{course_id}/lessons-progress for all 4 lessons."""
    client = progress_env["client"]
    headers = progress_env["alice_headers"]
    course_id = progress_env["course_id"]
    lesson_1_id = str(progress_env["lesson_1_id"])

    # Mark lesson 1 completed
    engine = progress_env["engine"]
    with Session(engine) as session:
        session.add(
            LessonProgress(
                user_id=str(progress_env["alice_id"]),
                lesson_id=lesson_1_id,
                status="COMPLETED",
                video_completed=True,
                quiz_completed=True,
            )
        )
        session.commit()

    response = client.get(f"/api/v1/courses/{course_id}/lessons-progress", headers=headers)
    assert response.status_code == 200
    items = response.json()

    assert len(items) == 4
    # Lesson 1 is COMPLETED
    assert items[0]["lesson_id"] == lesson_1_id
    assert items[0]["status"] == "COMPLETED"
    assert items[0]["video_completed"] is True
    assert items[0]["quiz_completed"] is True

    # Remaining lessons are NOT_STARTED
    for rem in items[1:]:
        assert rem["status"] == "NOT_STARTED"
        assert rem["video_completed"] is False
        assert rem["quiz_completed"] is False


def test_api_multi_tenant_isolation(progress_env):
    """
    Verifies that Bob receives 404 when querying Alice's course progress,
    recommendations, lesson-progress, and concept mastery endpoints.
    """
    client = progress_env["client"]
    bob_headers = progress_env["bob_headers"]
    course_id = progress_env["course_id"]
    lesson_id = progress_env["lesson_1_id"]

    # Bob tries to access Alice's course endpoints
    assert client.get(f"/api/v1/courses/{course_id}/progress", headers=bob_headers).status_code == 404
    assert client.get(f"/api/v1/courses/{course_id}/recommendations", headers=bob_headers).status_code == 404
    assert client.get(f"/api/v1/courses/{course_id}/lessons-progress", headers=bob_headers).status_code == 404
    assert client.get(f"/api/v1/courses/{course_id}/lessons/{lesson_id}/progress", headers=bob_headers).status_code == 404
    assert client.get(f"/api/v1/courses/{course_id}/mastery", headers=bob_headers).status_code == 404


def test_api_nonexistent_and_cross_course_lesson_rejection(progress_env):
    """
    Verifies that querying progress for a non-existent lesson or a lesson
    belonging to another course returns 404.
    """
    client = progress_env["client"]
    headers = progress_env["alice_headers"]
    course_id = progress_env["course_id"]
    engine = progress_env["engine"]

    # 1. Non-existent lesson
    fake_lesson_id = uuid4()
    res = client.get(f"/api/v1/courses/{course_id}/lessons/{fake_lesson_id}/progress", headers=headers)
    assert res.status_code == 404

    # 2. Lesson belonging to a different course
    with Session(engine) as session:
        other_course = Course(
            id=str(uuid4()),
            user_id=str(progress_env["alice_id"]),
            title="Other Course",
            domain="GENERAL",
            status="APPROVED",
        )
        session.add(other_course)
        session.flush()

        other_mod = Module(id=str(uuid4()), course_id=other_course.id, title="Mod", sequence_order=1)
        session.add(other_mod)
        session.flush()

        foreign_lesson = Lesson(id=str(uuid4()), module_id=other_mod.id, title="Foreign Lesson", sequence_order=1)
        session.add(foreign_lesson)
        session.commit()

        foreign_lesson_id = foreign_lesson.id

    # Alice queries course_id but passes foreign_lesson_id
    res_mismatch = client.get(f"/api/v1/courses/{course_id}/lessons/{foreign_lesson_id}/progress", headers=headers)
    assert res_mismatch.status_code == 404
    assert res_mismatch.json()["detail"] == "Lesson not found"

