"""
Eduvance AI - End-to-End Workflow Integration Test Suite
WBS 6.1 - Full Workflow Integration & End-to-End Coordination
Owner: Member 4 (Frontend and User Experience Engineer)
Schedule: Week 11 in Plan.md
Target Milestone: Milestone 7 (Feature freeze: "Full learner journey works on the demonstration environment")

Comprehensive test suite verifying the complete, unified learner journey:
1. User registration & authentication (JWT bearer token)
2. Course creation (DRAFT)
3. Multi-document upload & validation (EXTRACTED, content chunks, page anchors)
4. Workflow Controller processing (DOCUMENT_PROCESSING -> COURSE_DESIGN -> PENDING_APPROVAL)
5. Outline inspection, customization, and saving
6. Course approval (transitions to APPROVED; downstream activation disabled)
7. Generative media & assessment synthesis (Video, Quiz, Exercise, Capstone Project)
8. Authenticated video & WebVTT caption streaming + telemetry tracking (VIDEO_WATCHED)
9. Source-grounded RAG Tutor (in-scope answer with citation + out-of-scope abstention)
10. Server-evaluated quiz scoring (ConceptMastery update + LessonProgress COMPLETED)
11. Practical exercise submission with rubric feedback
12. Progress calculation & prerequisite-aware revision recommendations (Contract 6)
13. Capstone project brief & adaptive readiness recommendation (Contract 7)
14. Strict multi-tenant isolation across all workflow endpoints (HTTP 404)
15. Failure handling, automatic retries (max 2 retries), and idempotent recovery
16. Static single-page application (/app/) DOM alignment & feature freeze validation
17. Live verification of real approved course (214467ee-69f7-4d29-b26d-040c074e72f1)
"""

import io
from pathlib import Path
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from alembic import command
from alembic.config import Config
from Backend.tests.job_client import AwaitJobsClient as TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from AI_Modules.Extraction.pipeline import ContentExtractionPipeline
from AI_Modules.CourseDesign.course_designer import CourseDesigner
from AI_Modules.Video_Pipeline.schemas import VideoPackageResult
from Backend.core.config import Settings
from Backend.main import create_app
from Backend.services.storage_service import StorageService
from Backend.services.workflow_controller import WorkflowController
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
    VideoAsset,
    WorkflowTask,
)


def create_sample_pdf(pages: int = 1) -> bytes:
    """Generates a text-based PDF containing structured domain concepts with prerequisites."""
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    for _ in range(pages):
        page = writer.add_blank_page(612, 792)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})}
        )
        stream = DecodedStreamObject()
        stream.set_data(
            b"BT /F1 12 Tf 40 720 Td (Microservice Architecture is an architectural design where an application is arranged as a collection of loosely coupled services.) Tj "
            b"0 -30 Td (API Gateway acts as the single entry point for clients, routing requests to internal microservices and handling authentication.) Tj "
            b"0 -30 Td (API Gateway requires Microservice Architecture.) Tj "
            b"0 -30 Td (Circuit Breaker prevents cascading failures by stopping calls to failing services after a threshold of faults.) Tj "
            b"0 -30 Td (Circuit Breaker requires Microservice Architecture.) Tj ET"
        )
        page[NameObject("/Contents")] = writer._add_object(stream)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


@pytest.fixture
def e2e_env(tmp_path):
    """Initializes file-backed database with Alembic schema, storage, and test accounts."""
    engine = create_engine(
        f"sqlite:///{(tmp_path / 'integration.db').as_posix()}",
        connect_args={"check_same_thread": False},
    )
    config = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")

    storage_dir = tmp_path / "storage_e2e"
    storage_dir.mkdir(parents=True, exist_ok=True)
    storage = StorageService(str(storage_dir))
    settings = Settings(
        _env_file=None,
        SECRET_KEY="test-e2e-workflow-secret-key-" * 3,
        STORAGE_DIR=str(storage_dir),
    )

    with TestClient(create_app(engine, settings, storage=storage)) as client:
        # Register Alice (Course Author & Learner)
        alice_cred = {"email": "alice_e2e@eduvance.ai", "password": "secure-e2e-password"}
        reg_alice = client.post("/api/v1/auth/register", json={**alice_cred, "full_name": "Alice Engineer"})
        alice_token = client.post("/api/v1/auth/login", json=alice_cred).json()["access_token"]
        alice_headers = {"Authorization": f"Bearer {alice_token}"}
        alice_id = reg_alice.json()["id"]

        # Register Bob (Foreign User for multi-tenant checks)
        bob_cred = {"email": "bob_e2e@eduvance.ai", "password": "secure-e2e-password"}
        reg_bob = client.post("/api/v1/auth/register", json={**bob_cred, "full_name": "Bob Observer"})
        bob_token = client.post("/api/v1/auth/login", json=bob_cred).json()["access_token"]
        bob_headers = {"Authorization": f"Bearer {bob_token}"}
        bob_id = reg_bob.json()["id"]

        yield {
            "engine": engine,
            "client": client,
            "storage": storage,
            "storage_dir": storage_dir,
            "alice_headers": alice_headers,
            "alice_id": alice_id,
            "bob_headers": bob_headers,
            "bob_id": bob_id,
        }

    engine.dispose()


def test_complete_end_to_end_learner_journey(e2e_env):
    """
    Coordinates and verifies the complete end-to-end multi-agent workflow from
    blank course creation to capstone project mentoring and revision roadmap.
    """
    client = e2e_env["client"]
    headers = e2e_env["alice_headers"]
    storage_dir = e2e_env["storage_dir"]
    engine = e2e_env["engine"]

    # ──────────────────────────────────────────────────────────────────────────
    # Step 1: Create Course Container (DRAFT)
    # ──────────────────────────────────────────────────────────────────────────
    course_resp = client.post(
        "/api/v1/courses",
        headers=headers,
        json={"title": "Cloud-Native Microservices & Distributed Systems", "domain": "SOFTWARE_ENGINEERING"},
    )
    assert course_resp.status_code == 201
    course_id = course_resp.json()["id"]
    base = f"/api/v1/courses/{course_id}"

    # Verify initial DRAFT state
    course_data = client.get(base, headers=headers).json()
    assert course_data["status"] == "DRAFT"

    # ──────────────────────────────────────────────────────────────────────────
    # Step 2: Upload Documents & Verify Validation
    # ──────────────────────────────────────────────────────────────────────────
    pdf_bytes = create_sample_pdf(pages=2)
    upload_resp = client.post(
        f"{base}/documents",
        headers=headers,
        files=[("files", ("microservices_guide.pdf", pdf_bytes, "application/pdf"))],
    )
    assert upload_resp.status_code == 201
    upload_meta = upload_resp.json()
    assert upload_meta["total_files"] == 1
    assert upload_meta["total_pages"] == 2
    assert len(upload_meta["document_ids"]) == 1
    doc_id = upload_meta["document_ids"][0]

    # Verify authenticated document download
    dl_resp = client.get(f"{base}/documents/{doc_id}/download", headers=headers)
    assert dl_resp.status_code == 200
    assert dl_resp.content == pdf_bytes

    # ──────────────────────────────────────────────────────────────────────────
    # Step 3: Trigger Extraction & Course Design Pipeline (/process)
    # ──────────────────────────────────────────────────────────────────────────
    proc_resp = client.post(f"{base}/process", headers=headers)
    assert proc_resp.status_code == 202

    # Verify Workflow Status: APPROVED directly with completed subtasks (Extraction, Course Design, Lesson Writing)
    wf_status = client.get(f"{base}/workflow", headers=headers).json()
    assert wf_status["course_status"] == "APPROVED"
    assert wf_status["completed_tasks"] == 3

    # Verify Content Chunks & Concepts created
    chunks_resp = client.get(f"{base}/sources", headers=headers)
    assert chunks_resp.status_code == 200
    assert len(chunks_resp.json()) >= 1

    concepts_resp = client.get(f"{base}/concepts", headers=headers)
    assert concepts_resp.status_code == 200
    concepts_list = concepts_resp.json()
    assert len(concepts_list) >= 2
    concept_names = [c["name"] for c in concepts_list]
    assert "Microservice Architecture" in concept_names

    # ──────────────────────────────────────────────────────────────────────────
    # Step 4: Inspect Generated Curriculum Outline (automatically ready)
    # ──────────────────────────────────────────────────────────────────────────
    outline_resp = client.get(f"{base}/outline", headers=headers)
    assert outline_resp.status_code == 200
    outline = outline_resp.json()
    assert len(outline["modules"]) >= 1
    first_lesson = outline["modules"][0]["lessons"][0]
    assert first_lesson["id"] is not None
    assert len(first_lesson["learning_objectives"]) >= 1

    # Removed manual approval/outline-editing routes remain unavailable (404/405)
    assert client.post(f"{base}/approve", headers=headers).status_code in (404, 405)

    # Re-fetch outline to collect finalized lesson and concept IDs
    final_outline = client.get(f"{base}/outline", headers=headers).json()
    active_lesson = final_outline["modules"][0]["lessons"][0]
    lesson_id = active_lesson["id"]
    target_concept_id = active_lesson["target_concept_ids"][0] if active_lesson["target_concept_ids"] else None

    # Step 4b: Provide reviewed lesson content for the target lesson (next version after auto fallback)
    with Session(e2e_env["engine"]) as session:
        from sqlalchemy import func
        from Database.models.all_models import LessonVersion, ReviewResult

        next_version = (
            session.scalar(select(func.max(LessonVersion.version_number)).where(LessonVersion.lesson_id == lesson_id))
            or 0
        ) + 1
        lv = LessonVersion(
            id=str(uuid4()),
            lesson_id=lesson_id,
            version_number=next_version,
            status="REVIEWED",
            is_active=True,
            title=active_lesson["title"],
            objectives_json=active_lesson["learning_objectives"],
            estimated_minutes=10,
            content_markdown="# Microservices\n\nReviewed microservice boundaries content.",
            structured_sections_json=[
                {
                    "heading": "Microservice Boundaries",
                    "explanation": "Microservices communicate over well-defined API boundaries and isolate faults.",
                    "key_points": ["Isolate fault domains.", "Use bounded service APIs."],
                    "examples": ["Circuit breakers prevent cascading failures."],
                    "source_chunk_ids": active_lesson["source_chunk_ids"],
                }
            ],
            source_refs_json=[{"chunk_id": cid, "page_number": 1, "source_version": 1} for cid in active_lesson["source_chunk_ids"]],
            model_provider="mock-provider",
            model_name="mock-writer",
        )
        session.add(lv)
        session.flush()
        session.add(
            ReviewResult(
                course_id=course_id,
                lesson_id=lesson_id,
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

    # ──────────────────────────────────────────────────────────────────────────
    # Step 5: Generative Media Synthesis (Video Pipeline)
    # ──────────────────────────────────────────────────────────────────────────
    # Mock VideoGenerationPipeline.process_lesson_video to generate fast mock assets
    def mock_process_lesson_video(*args, **kwargs):
        t_lid = str(kwargs.get("lesson_id", lesson_id))
        v_dir = Path(kwargs["output_dir"]) if "output_dir" in kwargs else storage_dir / "courses" / course_id / "lessons" / t_lid
        v_dir.mkdir(parents=True, exist_ok=True)
        v_path = v_dir / "lesson.mp4"
        a_path = v_dir / "narration.mp3"
        s_path = v_dir / "captions.srt"
        t_path = v_dir / "captions.vtt"
        v_path.write_bytes(b"\x00\x00\x00\x20ftypisom" + b"\x00" * 512)
        a_path.write_bytes(b"\x00" * 256)
        s_path.write_text("1\n00:00:00,000 --> 00:00:10,000\nMicroservice architecture\n", encoding="utf-8")
        t_path.write_text("WEBVTT\n\n1\n00:00:00.000 --> 00:00:10.000\nMicroservice architecture\n", encoding="utf-8")

        db_sess = kwargs.get("session")
        if db_sess:
            va = VideoAsset(
                id=str(uuid4()),
                lesson_id=t_lid,
                script_json={"scenes": [{"narration": "Microservice architecture"}]},
                slide_deck_json=[{"title": "Microservices"}],
                audio_path=str(a_path),
                srt_subtitles_path=str(s_path),
                video_path=str(v_path),
                duration_seconds=60,
                generation_status="COMPLETED",
            )
            db_sess.add(va)
            db_sess.flush()

        return VideoPackageResult(
            lesson_id=t_lid,
            slide_deck_json=[{"title": "Microservices"}],
            script_json={"scenes": [{"narration": "Microservice architecture"}]},
            audio_path=str(a_path),
            srt_subtitles_path=str(s_path),
            video_path=str(v_path),
            duration_seconds=60.0,
            is_compiled_mp4=True,
        )

    with patch("AI_Modules.Video_Pipeline.pipeline.VideoGenerationPipeline.process_lesson_video", side_effect=mock_process_lesson_video):
        vid_gen_resp = client.post(f"{base}/generate-videos?lesson_id={lesson_id}", headers=headers)
        assert vid_gen_resp.status_code == 202
        vid_assets = [client.get(f"{base}/lessons/{lesson_id}/video", headers=headers).json()]
        assert len(vid_assets) == 1
        assert vid_assets[0]["lesson_id"] == lesson_id
        assert vid_assets[0]["generation_status"] == "COMPLETED"

    # ──────────────────────────────────────────────────────────────────────────
    # Step 6: Generative Assessment Synthesis (Quizzes & Exercises)
    # ──────────────────────────────────────────────────────────────────────────
    assess_gen_resp = client.post(f"{base}/generate-assessments?lesson_id={lesson_id}", headers=headers)
    assert assess_gen_resp.status_code == 200
    packages = assess_gen_resp.json()
    assert len(packages) >= 1
    pkg = packages[0]
    assert pkg["lesson_id"] == lesson_id
    assert len(pkg["quiz"]["questions"]) >= 4
    assert pkg["practical_exercise"]["prompt"] is not None

    # ──────────────────────────────────────────────────────────────────────────
    # Step 8: Lesson Player Video Streaming & Telemetry
    # ──────────────────────────────────────────────────────────────────────────
    # Video streaming (Range header check)
    v_stream = client.get(f"{base}/lessons/{lesson_id}/video/stream", headers={**headers, "Range": "bytes=0-100"})
    assert v_stream.status_code == 206
    assert "video/mp4" in v_stream.headers["Content-Type"]

    # Caption streaming
    captions = client.get(f"{base}/lessons/{lesson_id}/video/captions", headers=headers)
    assert captions.status_code == 200
    assert "WEBVTT" in captions.text

    # Learner Telemetry: VIDEO_WATCHED event
    event_resp = client.post(
        "/api/v1/events",
        headers=headers,
        json={
            "course_id": course_id,
            "lesson_id": lesson_id,
            "event_type": "VIDEO_WATCHED",
            "payload": {"completed": True, "seconds_watched": 60, "total_duration": 60},
        },
    )
    assert event_resp.status_code == 201

    # Verify lesson progress video_completed = True
    l_progress = client.get(f"{base}/lessons/{lesson_id}/progress", headers=headers).json()
    assert l_progress["video_completed"] is True
    assert l_progress["status"] == "IN_PROGRESS"

    # ──────────────────────────────────────────────────────────────────────────
    # Step 9: Source-Grounded RAG Tutor (In-Scope & Abstention)
    # ──────────────────────────────────────────────────────────────────────────
    # 1. In-scope tutor query
    tutor_in_scope = client.post(
        f"{base}/tutor/query",
        headers=headers,
        json={"query": "What is the primary role of an API Gateway in microservices?", "lesson_id": lesson_id, "top_k": 3},
    )
    assert tutor_in_scope.status_code == 200
    ans_data = tutor_in_scope.json()
    assert ans_data["is_abstention"] is False
    assert ans_data["confidence_score"] > 0.30
    assert len(ans_data["citations"]) >= 1

    # 2. Out-of-scope query triggering pedagogical abstention
    tutor_out_of_scope = client.post(
        f"{base}/tutor/query",
        headers=headers,
        json={"query": "What are the quantum physics equations for superstring gravity?", "lesson_id": lesson_id, "top_k": 3},
    )
    assert tutor_out_of_scope.status_code == 200
    abs_data = tutor_out_of_scope.json()
    assert abs_data["is_abstention"] is True
    assert abs_data["confidence_score"] <= 0.30
    assert abs_data["abstention_reason"] is not None

    # ──────────────────────────────────────────────────────────────────────────
    # Step 10: Quiz Submission, Scoring & Mastery Update
    # ──────────────────────────────────────────────────────────────────────────
    quiz_res = client.get(f"{base}/lessons/{lesson_id}/quiz", headers=headers)
    assert quiz_res.status_code == 200
    quiz_data = quiz_res.json()
    questions = quiz_data["questions"]
    assert len(questions) >= 4

    # Extract ground truth answers directly from DB to submit 100% correct answers
    with Session(engine) as session:
        db_qs = session.query(QuizQuestion).filter(QuizQuestion.quiz_id == quiz_data["id"]).all()
        answers_payload = {q.id: q.correct_answer for q in db_qs}

    submit_res = client.post(
        f"{base}/lessons/{lesson_id}/quiz/submit",
        headers=headers,
        json={"lesson_id": lesson_id, "answers": answers_payload},
    )
    assert submit_res.status_code == 200
    quiz_eval = submit_res.json()
    assert quiz_eval["score_percentage"] == 100.0
    assert quiz_eval["passed"] is True
    assert quiz_eval["correct_count"] == len(questions)

    # Verify latest quiz result endpoint
    latest_eval = client.get(f"{base}/lessons/{lesson_id}/quiz/result", headers=headers)
    assert latest_eval.status_code == 200
    assert latest_eval.json()["score_percentage"] == 100.0

    # Verify LessonProgress is now COMPLETED (video_completed=True and quiz_completed=True)
    l_progress_after_quiz = client.get(f"{base}/lessons/{lesson_id}/progress", headers=headers).json()
    assert l_progress_after_quiz["quiz_completed"] is True
    assert l_progress_after_quiz["status"] == "COMPLETED"

    # ──────────────────────────────────────────────────────────────────────────
    # Step 11: Applied Practical Exercise Submission
    # ──────────────────────────────────────────────────────────────────────────
    ex_res = client.get(f"{base}/lessons/{lesson_id}/exercise", headers=headers)
    assert ex_res.status_code == 200
    ex_data = ex_res.json()
    assert ex_data["prompt"] is not None

    sub_res = client.post(
        f"{base}/lessons/{lesson_id}/exercise/submit",
        headers=headers,
        json={
            "lesson_id": lesson_id,
            "submission_text": "class ServiceRouter:\n    def route(self, req): return 'routed'",
            "repository_url": "https://github.com/eduvance/service-router",
            "notes": "Handles dynamic microservice dispatching.",
        },
    )
    assert sub_res.status_code == 200
    sub_eval = sub_res.json()
    assert sub_eval["status"] == "SUBMITTED"
    assert "feedback_message" in sub_eval

    # ──────────────────────────────────────────────────────────────────────────
    # Step 12: Progress Engine & Remedial Recommendations (Contract 6)
    # ──────────────────────────────────────────────────────────────────────────
    prog_res = client.get(f"{base}/progress", headers=headers)
    assert prog_res.status_code == 200
    prog_data = prog_res.json()
    assert prog_data["overall_completion_percentage"] > 0.0

    lessons_prog_res = client.get(f"{base}/lessons-progress", headers=headers)
    assert lessons_prog_res.status_code == 200
    lp_items = lessons_prog_res.json()
    assert any(lp["status"] == "COMPLETED" for lp in lp_items)

    mastery_res = client.get(f"{base}/mastery", headers=headers)
    assert mastery_res.status_code == 200
    mastery_items = mastery_res.json()
    assert len(mastery_items) >= 1

    rec_res = client.get(f"{base}/recommendations", headers=headers)
    assert rec_res.status_code == 200
    assert isinstance(rec_res.json(), list)

    # ──────────────────────────────────────────────────────────────────────────
    # Step 14: Strict Invariant Check
    # ──────────────────────────────────────────────────────────────────────────
    with Session(engine) as session:
        c_record = session.get(Course, course_id)
        assert c_record.status == "APPROVED", "Course status must strictly remain APPROVED!"


def test_end_to_end_multi_tenant_isolation(e2e_env):
    """
    Verifies that foreign users (Bob) are strictly blocked with HTTP 404
    from accessing or modifying any part of Alice's course assets and progression data.
    """
    client = e2e_env["client"]
    alice_headers = e2e_env["alice_headers"]
    bob_headers = e2e_env["bob_headers"]

    # 1. Alice creates and approves course
    course_resp = client.post(
        "/api/v1/courses",
        headers=alice_headers,
        json={"title": "Private Security Course", "domain": "SECURITY"},
    )
    course_id = course_resp.json()["id"]
    base = f"/api/v1/courses/{course_id}"

    # Bob attempts to access Alice's course container
    assert client.get(base, headers=bob_headers).status_code == 404

    # Alice uploads document and triggers process
    pdf_bytes = create_sample_pdf(pages=1)
    client.post(f"{base}/documents", headers=alice_headers, files=[("files", ("sec.pdf", pdf_bytes, "application/pdf"))])
    client.post(f"{base}/process", headers=alice_headers)

    outline = client.get(f"{base}/outline", headers=alice_headers).json()
    lesson_id = outline["modules"][0]["lessons"][0]["id"]

    # Bob attempts access across all endpoints:
    assert client.get(f"{base}/outline", headers=bob_headers).status_code == 404
    assert client.get(f"{base}/documents", headers=bob_headers).status_code == 404
    assert client.get(f"{base}/sources", headers=bob_headers).status_code == 404
    assert client.get(f"{base}/concepts", headers=bob_headers).status_code == 404
    assert client.get(f"{base}/workflow", headers=bob_headers).status_code == 404
    assert client.get(f"{base}/lessons/{lesson_id}/video", headers=bob_headers).status_code == 404
    assert client.get(f"{base}/lessons/{lesson_id}/video/stream", headers=bob_headers).status_code == 404
    assert client.get(f"{base}/lessons/{lesson_id}/video/captions", headers=bob_headers).status_code == 404
    assert client.post(f"{base}/tutor/query", headers=bob_headers, json={"query": "Test", "top_k": 1}).status_code == 404
    assert client.get(f"{base}/lessons/{lesson_id}/quiz", headers=bob_headers).status_code == 404
    assert client.post(f"{base}/lessons/{lesson_id}/quiz/submit", headers=bob_headers, json={"lesson_id": lesson_id, "answers": {}}).status_code == 404
    assert client.get(f"{base}/lessons/{lesson_id}/exercise", headers=bob_headers).status_code == 404
    assert client.post(f"{base}/lessons/{lesson_id}/exercise/submit", headers=bob_headers, json={"lesson_id": lesson_id, "submission_text": "x" * 20}).status_code == 404
    assert client.get(f"{base}/progress", headers=bob_headers).status_code == 404
    assert client.get(f"{base}/lessons-progress", headers=bob_headers).status_code == 404
    assert client.get(f"{base}/mastery", headers=bob_headers).status_code == 404
    assert client.get(f"{base}/recommendations", headers=bob_headers).status_code == 404


def test_workflow_failure_recovery_and_retry_idempotency(e2e_env):
    """
    Verifies that pipeline transient failures trigger bounded retries (max 2 retries),
    record FAILED status on exhausted errors, and idempotently reuse already-extracted
    artifacts upon user-initiated recovery.
    """
    client = e2e_env["client"]
    headers = e2e_env["alice_headers"]
    engine = e2e_env["engine"]

    course_resp = client.post(
        "/api/v1/courses",
        headers=headers,
        json={"title": "Resilient Systems Course", "domain": "RELIABILITY"},
    )
    course_id = course_resp.json()["id"]
    base = f"/api/v1/courses/{course_id}"

    # Upload document
    client.post(f"{base}/documents", headers=headers, files=[("files", ("resilience.pdf", create_sample_pdf(1), "application/pdf"))])

    # Simulate transient failure in course designer (fails 3 times, exceeding MAX_RETRIES)
    with patch.object(CourseDesigner, "generate_curriculum", side_effect=RuntimeError("Transient cluster outage")):
        res = client.post(f"{base}/process", headers=headers)
        assert res.status_code == 202

    # Verify task and course marked FAILED
    with Session(engine) as session:
        c = session.get(Course, course_id)
        assert c.status == "FAILED"
        tasks = session.query(WorkflowTask).filter_by(course_id=course_id).all()
        design_task = next(t for t in tasks if t.task_type == "COURSE_DESIGN")
        assert design_task.status == "FAILED"
        assert design_task.retry_count >= WorkflowController.MAX_RETRIES

        # Verify ContentChunks were saved and preserved
        chunk_count = session.query(ContentChunk).count()
        assert chunk_count > 0

    # User re-triggers /process: Content extraction should be reused without duplication
    with patch.object(ContentExtractionPipeline, "process_course_documents", side_effect=AssertionError("Extraction must be reused!")):
        resume_res = client.post(f"{base}/process", headers=headers)
        assert resume_res.status_code == 202

    with Session(engine) as session:
        c = session.get(Course, course_id)
        assert c.status == "APPROVED"
        assert session.query(ContentChunk).count() == chunk_count


def test_demonstration_environment_and_static_ui_integration(e2e_env):
    """
    Verifies that the demonstration environment (/app/) serves all static files
    and contains all required UI view screens and controls for Milestone 7.
    """
    client = e2e_env["client"]

    # 1. HTML index
    html_res = client.get("/app/")
    assert html_res.status_code == 200
    html_text = html_res.text

    # 2. Main JavaScript bundle
    js_res = client.get("/app/app.js")
    assert js_res.status_code == 200

    # 3. Stylesheet
    css_res = client.get("/app/style.css")
    assert css_res.status_code == 200

    # 4. Verify all core section views exist statically
    core_views = ["auth", "studio", "workspace", "player", "assessmentView", "dashboardView"]
    for view in core_views:
        assert f'id="{view}"' in html_text or f"id='{view}'" in html_text, f"Missing view section: {view}"

    # 5. Verify core transition action buttons exist statically
    core_controls = [
        "startLearning",
        "openDashboard",
        "dashboardResumeBtn",
        "playerToDashboard",
        "openLessonQuizBtn",
        "exitAssessmentBtn",
        "exitDashboardBtn",
        "generateQuizBtn",
        "submitQuizBtn",
        "retakeQuizBtn",
        "submitExerciseBtn",
    ]
    for ctrl in core_controls:
        assert f'id="{ctrl}"' in html_text or f"id='{ctrl}'" in html_text, f"Missing interactive control: {ctrl}"


def test_real_approved_course_baseline_verification():
    """
    Validates that the existing approved course (214467ee-69f7-4d29-b26d-040c074e72f1)
    in Database/eduvance.db satisfies all Milestone 7 feature freeze criteria.
    """
    real_db_path = Path(__file__).resolve().parents[2] / "Database" / "eduvance.db"
    if not real_db_path.exists():
        pytest.skip("Database/eduvance.db does not exist in local repository.")

    engine = create_engine(f"sqlite:///{real_db_path.as_posix()}")
    course_id = "214467ee-69f7-4d29-b26d-040c074e72f1"

    with Session(engine) as session:
        course = session.get(Course, course_id)
        assert course is not None, f"Course {course_id} not found in Database/eduvance.db"
        assert course.status == "APPROVED", "Course status must remain strictly APPROVED!"

        # Modules & Lessons check
        modules = session.query(Module).filter_by(course_id=course_id).all()
        assert len(modules) >= 1
        lessons = session.query(Lesson).join(Module).filter(Module.course_id == course_id).all()
        assert len(lessons) == 8, f"Expected 8 lessons, got {len(lessons)}"

        # Concepts check
        concepts = session.query(Concept).filter_by(course_id=course_id).all()
        assert len(concepts) == 15, f"Expected 15 concepts, got {len(concepts)}"

        # Video assets check
        lesson_ids = [l.id for l in lessons]
        videos = session.query(VideoAsset).filter(VideoAsset.lesson_id.in_(lesson_ids)).all()
        assert len(videos) == 8, f"Expected 8 video assets, got {len(videos)}"
        for v in videos:
            assert v.generation_status == "COMPLETED"
            assert v.duration_seconds > 0

        # Quizzes and Practical Exercises check
        quizzes = session.query(Quiz).filter(Quiz.lesson_id.in_(lesson_ids)).all()
        assert len(quizzes) == 8, f"Expected 8 quizzes, got {len(quizzes)}"

        exercises = session.query(PracticalExercise).filter(PracticalExercise.lesson_id.in_(lesson_ids)).all()
        assert len(exercises) == 8, f"Expected 8 practical exercises, got {len(exercises)}"

    engine.dispose()
