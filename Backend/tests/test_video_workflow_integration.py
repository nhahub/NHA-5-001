"""
Eduvance AI - Video Pipeline Workflow Controller Integration Tests
WBS 4.3 - Video Generation & Workflow Orchestration Verification

Tests:
- Generation of video assets from actual approved course lessons
- WorkflowController status tracking and task lifecycle (PENDING -> RUNNING -> COMPLETED)
- Retry handling upon failure up to MAX_RETRIES (2 retries)
- Persistence of VideoAsset records with video_path, audio_path, srt_subtitles_path, duration
- Verification that course status remains APPROVED (never prematurely marked ACTIVE)
- REST API endpoint authentication, isolation, and asset retrieval

Owner: Member 3 (Generative Media and Assessment Engineer)
"""

from pathlib import Path
from uuid import uuid4
from unittest.mock import patch

import pytest
from alembic import command
from alembic.config import Config
from Backend.tests.job_client import AwaitJobsClient as TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from Backend.core.config import Settings
from Backend.main import create_app
from Backend.services.storage_service import StorageService
from Backend.services.workflow_controller import WorkflowController
from Database.models.all_models import (
    Base,
    Concept,
    ContentChunk,
    Course,
    Document,
    Lesson,
    LessonVersion,
    Module,
    ReviewResult,
    User,
    VideoAsset,
    WorkflowTask,
)


@pytest.fixture
def video_workflow_env(tmp_path):
    """Sets up an file-backed SQLite database and test storage directory."""
    engine = create_engine(
        f"sqlite:///{(tmp_path / 'integration.db').as_posix()}",
        connect_args={"check_same_thread": False},
    )
    config = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")

    storage_dir = tmp_path / "storage"
    storage_dir.mkdir(parents=True, exist_ok=True)
    storage = StorageService(str(storage_dir))
    settings = Settings(_env_file=None, SECRET_KEY="test-only-video-workflow-key-" * 3, STORAGE_DIR=str(storage_dir))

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

        # Seed approved course for Alice directly in DB
        with Session(engine) as session:
            course = Course(
                id=str(uuid4()),
                user_id=alice_id,
                title="Algorithms and Data Structures",
                domain="Computer Science",
                status="APPROVED",
            )
            session.add(course)
            session.flush()

            doc = Document(
                id=str(uuid4()),
                course_id=course.id,
                filename="algorithms.pdf",
                file_path="mock/algorithms.pdf",
                file_hash_sha256="0" * 64,
                page_count=4,
                file_size_bytes=8192,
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
                    "Sorting algorithms arrange elements in a sequence according to a defined order. "
                    "Quicksort is an efficient divide-and-conquer algorithm with average O(n log n) runtime."
                ),
                token_count=35,
                metadata_json={"section_header": "Sorting Fundamentals"},
            )
            chunk2 = ContentChunk(
                id=str(uuid4()),
                document_id=doc.id,
                chunk_index=1,
                page_number=2,
                text_content=(
                    "Quicksort selects a pivot element and partitions the array such that elements smaller than "
                    "the pivot come before it, and greater elements come after it. It then recursively sorts sub-arrays."
                ),
                token_count=42,
                metadata_json={"section_header": "Quicksort Partitioning"},
            )
            session.add_all([chunk1, chunk2])
            session.flush()

            concept = Concept(
                id=str(uuid4()),
                course_id=course.id,
                name="Quicksort Algorithm",
                description="Divide-and-conquer sorting technique using pivot-based partitioning.",
                difficulty="INTERMEDIATE",
                prerequisite_concept_ids=[],
                source_chunk_ids=[chunk1.id, chunk2.id],
            )
            session.add(concept)
            session.flush()

            module = Module(
                id=str(uuid4()),
                course_id=course.id,
                title="Module 1: Divide and Conquer Algorithms",
                sequence_order=1,
            )
            session.add(module)
            session.flush()

            lesson = Lesson(
                id=str(uuid4()),
                module_id=module.id,
                title="Quicksort Mechanics and Analysis",
                sequence_order=1,
                learning_objectives=[
                    "Explain the quicksort partitioning procedure.",
                    "Analyze time complexity in average and worst cases.",
                ],
                target_concept_ids=[concept.id],
                source_chunk_ids=[chunk1.id, chunk2.id],
            )
            session.add(lesson)
            session.flush()

            lv = LessonVersion(
                id=str(uuid4()),
                lesson_id=lesson.id,
                version_number=1,
                status="REVIEWED",
                is_active=True,
                title=lesson.title,
                objectives_json=lesson.learning_objectives,
                estimated_minutes=12,
                content_markdown="# Quicksort Mechanics\n\nQuicksort uses pivot partitioning.",
                structured_sections_json=[
                    {
                        "heading": "Quicksort Partitioning",
                        "explanation": "Quicksort selects a pivot element and partitions the array into smaller and greater partitions.",
                        "key_points": ["Select pivot cleanly.", "Recursively sort partitions."],
                        "examples": ["Partition [4, 2, 7, 1] around pivot 4."],
                        "source_chunk_ids": [chunk1.id, chunk2.id],
                    }
                ],
                source_refs_json=[
                    {"chunk_id": chunk1.id, "document_id": doc.id, "page_number": 1, "source_version": 1},
                    {"chunk_id": chunk2.id, "document_id": doc.id, "page_number": 2, "source_version": 1},
                ],
                model_provider="mock-provider",
                model_name="mock-writer",
            )
            session.add(lv)
            session.flush()
            session.add(
                ReviewResult(
                    course_id=course.id,
                    lesson_id=lesson.id,
                    lesson_version_id=lv.id,
                    target_type="LESSON",
                    revision_round=0,
                    decision="APPROVED",
                    passed=True,
                    findings_json=[],
                    coverage_metrics_json={},
                    reviewer_model="mock-reviewer",
                )
            )
            session.commit()

            course_id = course.id
            lesson_id = lesson.id

        yield {
            "client": client,
            "engine": engine,
            "storage": storage,
            "alice_headers": alice_headers,
            "bob_headers": bob_headers,
            "course_id": course_id,
            "lesson_id": lesson_id,
        }

    engine.dispose()


def test_video_generation_requires_approved_course(video_workflow_env):
    engine = video_workflow_env["engine"]
    storage = video_workflow_env["storage"]
    course_id = video_workflow_env["course_id"]
    lesson_id = video_workflow_env["lesson_id"]
    controller = WorkflowController()

    with Session(engine) as session:
        # Change status to DRAFT
        course = session.get(Course, course_id)
        course.status = "DRAFT"
        session.commit()

        with pytest.raises(ValueError, match="APPROVED status"):
            controller.run_video_generation(
                session=session,
                course_id=course_id,
                storage=storage,
                lesson_id=lesson_id,
                prefer_offline_mock=True,
            )


def test_video_generation_workflow_controller_execution(video_workflow_env):
    engine = video_workflow_env["engine"]
    storage = video_workflow_env["storage"]
    course_id = video_workflow_env["course_id"]
    lesson_id = video_workflow_env["lesson_id"]
    controller = WorkflowController()

    with Session(engine) as session:
        # Run video generation with offline mock for fast test isolation
        assets = controller.run_video_generation(
            session=session,
            course_id=course_id,
            storage=storage,
            lesson_id=lesson_id,
            prefer_offline_mock=True,
        )

        assert len(assets) == 1
        asset = assets[0]
        assert asset.lesson_id == str(lesson_id)
        assert asset.generation_status == "COMPLETED"
        assert asset.duration_seconds > 0
        assert asset.video_path is not None
        assert asset.audio_path is not None
        assert asset.srt_subtitles_path is not None

        # Verify WorkflowTask was recorded and completed
        tasks = session.query(WorkflowTask).filter_by(course_id=str(course_id)).all()
        assert len(tasks) >= 1
        video_task = next(t for t in tasks if "VIDEO_GENERATION" in t.task_type)
        assert video_task.status == "COMPLETED"
        assert video_task.retry_count == 0
        assert video_task.completed_at is not None

        # Verify Course status is STILL APPROVED (NOT ACTIVE)
        course = session.get(Course, course_id)
        assert course.status == "APPROVED"
        assert course.status != "ACTIVE"


def test_video_generation_retries_on_failure(video_workflow_env):
    engine = video_workflow_env["engine"]
    storage = video_workflow_env["storage"]
    course_id = video_workflow_env["course_id"]
    lesson_id = video_workflow_env["lesson_id"]
    controller = WorkflowController()

    with Session(engine) as session:
        # Force a failure inside the pipeline
        with patch("AI_Modules.Video_Pipeline.pipeline.VideoGenerationPipeline.process_lesson_video", side_effect=RuntimeError("Simulated FFmpeg failure")):
            with pytest.raises(RuntimeError, match="Video generation failed after 3 attempts"):
                controller.run_video_generation(
                    session=session,
                    course_id=course_id,
                    storage=storage,
                    lesson_id=lesson_id,
                    prefer_offline_mock=True,
                )

        # Verify task is FAILED with retry_count == 3
        tasks = session.query(WorkflowTask).filter_by(course_id=str(course_id)).all()
        video_task = next(t for t in tasks if "VIDEO_GENERATION" in t.task_type)
        assert video_task.status == "FAILED"
        assert video_task.retry_count == 3
        assert "Simulated FFmpeg failure" in video_task.error_log


def test_api_generate_videos_endpoint(video_workflow_env):
    client = video_workflow_env["client"]
    alice_headers = video_workflow_env["alice_headers"]
    bob_headers = video_workflow_env["bob_headers"]
    course_id = video_workflow_env["course_id"]
    lesson_id = video_workflow_env["lesson_id"]

    # 1. Unauthenticated request -> 401
    resp_no_auth = client.post(f"/api/v1/courses/{course_id}/generate-videos")
    assert resp_no_auth.status_code == 401

    # 2. Bob attempts to generate videos for Alice's course -> 404
    resp_foreign = client.post(
        f"/api/v1/courses/{course_id}/generate-videos",
        headers=bob_headers,
    )
    assert resp_foreign.status_code == 404

    # 3. Alice generates video for specific lesson (using mock TTS in test)
    from AI_Modules.Video_Pipeline.audio_synthesizer import AudioSynthesizer
    with patch.object(AudioSynthesizer, "synthesize_slide_audio", autospec=True) as mock_synth:
        async def mock_audio(self, text, output_path, voice=None):
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            self._write_offline_audio_stub(output_path, 15.0)
            return 15.0
        mock_synth.side_effect = mock_audio

        resp_gen = client.post(
            f"/api/v1/courses/{course_id}/generate-videos?lesson_id={lesson_id}",
            headers=alice_headers,
        )
        assert resp_gen.status_code == 202
        data = [client.get(f"/api/v1/courses/{course_id}/lessons/{lesson_id}/video", headers=alice_headers).json()]
        assert len(data) == 1
        assert data[0]["lesson_id"] == str(lesson_id)
        assert data[0]["generation_status"] == "COMPLETED"
        assert data[0]["duration_seconds"] > 0

    # 4. Fetch lesson video metadata via GET endpoint
    resp_get = client.get(
        f"/api/v1/courses/{course_id}/lessons/{lesson_id}/video",
        headers=alice_headers,
    )
    assert resp_get.status_code == 200
    video_meta = resp_get.json()
    assert video_meta["lesson_id"] == str(lesson_id)
    assert video_meta["generation_status"] == "COMPLETED"

    # 5. Non-existent lesson returns 404
    resp_missing = client.get(
        f"/api/v1/courses/{course_id}/lessons/{uuid4()}/video",
        headers=alice_headers,
    )
    assert resp_missing.status_code == 404

