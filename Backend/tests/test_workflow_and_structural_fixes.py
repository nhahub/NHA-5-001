"""
Tests for Update Plan Phase 3 — Core Workflow & Structural Improvements.

Covers:
- P3.1: Downstream asset task failures preserve APPROVED course state and surface real player API errors.
"""

from pathlib import Path
from unittest.mock import MagicMock
from uuid import UUID

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from Backend.core.config import Settings
from Backend.main import create_app
from Backend.services.workflow_controller import WorkflowController
from Database.models.all_models import (
    Concept,
    ContentChunk,
    Course,
    Document,
    Lesson,
    Module,
)


@pytest.fixture
def phase3_course_env():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    config = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")

    settings = Settings(_env_file=None, SECRET_KEY="test-only-phase3-key-" * 3)
    with TestClient(create_app(engine, settings)) as client:
        cred = {"email": "p3user@example.com", "password": "valid-password-123"}
        client.post("/api/v1/auth/register", json={**cred, "full_name": "Phase Three User"})
        token = client.post("/api/v1/auth/login", json=cred).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        course_id = client.post(
            "/api/v1/courses",
            headers=headers,
            json={"title": "Phase 3 Structural Course", "domain": "Engineering"},
        ).json()["id"]

        with Session(engine) as session:
            course = session.get(Course, course_id)
            course.status = "APPROVED"

            doc = Document(
                course_id=course_id,
                filename="engineering.pdf",
                file_path="uploads/eng.pdf",
                file_hash_sha256="e" * 64,
                page_count=2,
                file_size_bytes=2048,
                upload_status="EXTRACTED",
            )
            session.add(doc)
            session.flush()

            chunk = ContentChunk(
                document_id=doc.id,
                chunk_index=0,
                page_number=1,
                text_content="Distributed fault isolation ensures downstream failures remain recoverable.",
                token_count=16,
            )
            session.add(chunk)
            session.flush()

            concept = Concept(
                course_id=course_id,
                name="Fault Isolation",
                description="Preventing localized errors from corrupting parent state.",
                source_chunk_ids=[chunk.id],
            )
            session.add(concept)
            session.flush()

            mod = Module(course_id=course_id, title="Module 1", sequence_order=1)
            session.add(mod)
            session.flush()

            lesson = Lesson(
                module_id=mod.id,
                title="Lesson 1: Recovery",
                sequence_order=1,
                learning_objectives=["Isolate failures cleanly", "Recover downstream assets"],
                target_concept_ids=[concept.id],
                source_chunk_ids=[chunk.id],
            )
            session.add(lesson)
            session.commit()

            yield {
                "client": client,
                "engine": engine,
                "headers": headers,
                "course_id": course_id,
                "lesson_id": lesson.id,
            }


def test_asset_failure_preserves_approved_course_and_allows_recovery(phase3_course_env):
    """
    Task P3.1: Exhausted retries on VIDEO_GENERATION / ASSESSMENT_GENERATION / PROJECT_GENERATION
    must mark only the task FAILED while leaving the APPROVED course recoverable.
    """
    env = phase3_course_env
    controller = WorkflowController()
    course_uuid = UUID(env["course_id"])
    lesson_uuid = UUID(env["lesson_id"])

    with Session(env["engine"]) as session:
        # 1. Exhaust VIDEO_GENERATION retries via fail_task directly -> course remains APPROVED
        v_task = controller.create_task(session, course_uuid, f"VIDEO_GENERATION_{lesson_uuid}")
        for _ in range(controller.MAX_RETRIES + 1):
            v_task = controller.fail_task(session, v_task.id, "Synthetic TTS timeout")

        assert v_task.status == "FAILED"
        assert session.get(Course, env["course_id"]).status == "APPROVED"

        # 2. Inject failure into run_assessment_generation -> fails task, course remains APPROVED
        failing_pipeline = MagicMock()
        failing_pipeline.process_lesson_assessment.side_effect = RuntimeError("Transient grading schema failure")

        with pytest.raises(RuntimeError, match="Assessment generation failed after 3 attempts"):
            controller.run_assessment_generation(
                session=session,
                course_id=course_uuid,
                lesson_id=lesson_uuid,
                assessment_pipeline=failing_pipeline,
            )

        assert session.get(Course, env["course_id"]).status == "APPROVED"

        # 3. Retry recovery on live endpoint succeeds because course remained APPROVED!
        res = env["client"].post(
            f"/api/v1/courses/{env['course_id']}/generate-assessments?lesson_id={env['lesson_id']}",
            headers=env["headers"],
        )
        assert res.status_code == 200
        assert len(res.json()) == 1


def test_player_displays_real_api_error_message_when_video_missing():
    """
    Task P3.1: Frontend loadVideoForLesson must surface real API error details
    instead of silently masking errors with generic 'has not been generated yet'.
    """
    app_js = (Path(__file__).resolve().parents[2] / "Frontend" / "app.js").read_text(encoding="utf-8")
    assert "has not been generated yet" not in app_js
    assert "Video unavailable for" in app_js
    assert "errBody.detail" in app_js


def test_multipage_pdf_chunk_citations_match_exact_source_page():
    """
    Task P3.2: Multi-page PDF chunks never attribute page-2-only sentences to page 1.
    """
    from uuid import uuid4
    from AI_Modules.Extraction.chunker import DocumentChunker
    from AI_Modules.Extraction.schemas import ExtractedPage

    pages = [
        ExtractedPage(
            page_number=1,
            text="Introductory thermodynamics discusses heat transfer and baseline entropy principles.",
            char_count=83,
            word_count=10,
        ),
        ExtractedPage(
            page_number=2,
            text="Carnot efficiency depends exclusively on reservoir temperatures expressed in Kelvin.",
            char_count=84,
            word_count=10,
        ),
    ]
    chunks = DocumentChunker().chunk_pages(pages, document_id=uuid4())
    carnot_chunks = [c for c in chunks if "Carnot efficiency" in c.text_content]
    assert len(carnot_chunks) == 1
    assert carnot_chunks[0].page_number == 2
    assert all(c.page_number != 1 or "Carnot efficiency" not in c.text_content for c in chunks)


def test_video_asset_response_contains_no_local_filesystem_paths(phase3_course_env):
    """
    Task P3.3: VideoAssetResponse and GET .../video must expose safe API stream URLs
    and availability flags instead of local filesystem paths.
    """
    from Backend.core.progress_schemas import VideoAssetResponse
    from Database.models.all_models import VideoAsset

    for forbidden_field in ("video_path", "audio_path", "srt_subtitles_path"):
        assert forbidden_field not in VideoAssetResponse.model_fields

    env = phase3_course_env
    with Session(env["engine"]) as session:
        va = VideoAsset(
            lesson_id=env["lesson_id"],
            slide_deck_json=[{"title": "Slide 1"}],
            script_json=[{"text": "Hello"}],
            video_path="C:\\secret_server_dir\\Backend\\storage\\lesson.mp4",
            audio_path="/var/lib/eduvance/narration.mp3",
            srt_subtitles_path="/var/lib/eduvance/subtitles.srt",
            duration_seconds=45,
            generation_status="COMPLETED",
        )
        session.add(va)
        session.commit()

    resp = env["client"].get(
        f"/api/v1/courses/{env['course_id']}/lessons/{env['lesson_id']}/video",
        headers=env["headers"],
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "video_path" not in body
    assert "audio_path" not in body
    assert "srt_subtitles_path" not in body
    assert "secret_server_dir" not in resp.text
    assert "/var/lib/eduvance" not in resp.text
    assert body["has_video"] is True
    assert body["has_audio"] is True
    assert body["has_subtitles"] is True
    assert body["stream_url"] == f"/api/v1/courses/{env['course_id']}/lessons/{env['lesson_id']}/video/stream"
    assert body["captions_url"] == f"/api/v1/courses/{env['course_id']}/lessons/{env['lesson_id']}/video/captions"


def test_frontend_real_watch_time_tracking_blocks_seek_ahead():
    """
    Task P3.4: Seeking directly to 90% in Frontend/app.js must NOT mark a lesson watched.
    Only >= 80% unique watched duration qualifies.
    """
    import subprocess

    app_js_path = Path(__file__).resolve().parents[2] / "Frontend" / "app.js"
    node_script = """
    const fs = require('fs');
    const vm = require('vm');
    const code = fs.readFileSync(process.argv[1], 'utf8');

    const nodes = new Map();
    const getNode = (id) => {
      if (!nodes.has(id)) {
        nodes.set(id, {
          textContent: '',
          hidden: false,
          disabled: false,
          children: [],
          style: {},
          className: '',
          classList: { toggle: () => {} },
          replaceChildren: () => {},
          append: () => {},
          querySelectorAll: () => [],
        });
      }
      return nodes.get(id);
    };

    const document = {
      getElementById: getNode,
      createElement: () => getNode(Math.random()),
      createTextNode: (t) => ({ textContent: t }),
      querySelectorAll: () => [],
    };
    const sandbox = {
      document,
      window: { location: { origin: 'http://localhost' } },
      fetch: () => Promise.resolve({ ok: true, json: async () => ({}) }),
      FormData: class {},
      URL: { createObjectURL: () => '', revokeObjectURL: () => {} },
      clearTimeout: () => {},
      setTimeout: () => 0,
      console,
    };
    vm.runInNewContext(code, sandbox);

    const dur = 60;
    // 1. Seek directly from 0s to 54s (90%) -> delta=54s > 2s -> MUST NOT qualify!
    sandbox.recordWatchProgressTick('lesson-seek', 0, dur, false);
    const jumpRes = sandbox.recordWatchProgressTick('lesson-seek', 54, dur, false);
    if (jumpRes.qualified || jumpRes.uniqueSeconds !== 0) {
      throw new Error('Seek jump falsely counted: ' + JSON.stringify(jumpRes));
    }

    // Play last 5 seconds after seek (54..59) -> uniqueSeconds=5 (< 48s) -> MUST NOT qualify!
    for (let t = 55; t <= 59; t++) {
      const r = sandbox.recordWatchProgressTick('lesson-seek', t, dur, false);
      if (r.qualified) throw new Error('Partial post-seek playback falsely qualified at t=' + t);
    }

    // 2. Rewatching first 10s three times only credits 10s unique time (no double counting)
    for (let rep = 0; rep < 3; rep++) {
      for (let t = 0; t <= 10; t++) {
        const r = sandbox.recordWatchProgressTick('lesson-replay', t, dur, false);
        if (r.qualified) throw new Error('Rewatch loop falsely qualified');
      }
    }
    const replayUnique = sandbox.getUniqueWatchedSeconds('lesson-replay', null);
    if (replayUnique !== 10) {
      throw new Error('Expected 10 unique seconds on replay, got ' + replayUnique);
    }

    // 3. Legitimate continuous watch of 48s (80% of 60s) -> MUST qualify!
    let lastRes = null;
    for (let t = 0; t <= 48; t++) {
      lastRes = sandbox.recordWatchProgressTick('lesson-real', t, dur, false);
    }
    if (!lastRes.qualified || lastRes.uniqueSeconds < 48) {
      throw new Error('Genuine 80% playback failed to qualify: ' + JSON.stringify(lastRes));
    }
    console.log('WATCH_TRACKING_OK');
    """

    proc = subprocess.run(
        ["node", "-e", node_script, str(app_js_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "WATCH_TRACKING_OK" in proc.stdout
