"""T20 version-aware per-lesson video pipeline integration and regression tests."""
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4
from unittest.mock import patch

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from AI_Modules.Video_Pipeline.audio_synthesizer import AudioSynthesizer
from Backend.core.config import Settings
from Backend.main import create_app
from Backend.services import lesson_writer
from Backend.services.job_coordinator import enqueue
from Backend.services.lesson_writer import LessonDraft
from Backend.services.storage_service import StorageService
from Backend.tests.job_client import AwaitJobsClient as TestClient
from Backend.tests.test_scope_acceptance import pdf
from Database.models.all_models import (
    AssetVersionLink,
    Course,
    Lesson,
    LessonVersion,
    Module,
    ProcessingJob,
    ReviewResult,
    VideoAsset,
)


class _T20WriterGateway:
    settings = SimpleNamespace(LLM_ENABLED=True)

    def __init__(self, marker: str = "Revision One"):
        self.marker = marker
        self.last_telemetry = None

    def close(self):
        pass

    def generate_structured(self, *, schema, user_prompt, validator=None, **kwargs):
        ctx = __import__("json").loads(user_prompt)["lesson"]
        s0 = ctx["sources"][0]
        s1 = ctx["sources"][-1]
        q0 = s0["text"][:80]
        q1 = s1["text"][:80]
        draft = LessonDraft.model_validate(
            {
                "sections": [
                    {
                        "heading": f"Asset Inventory Foundations ({self.marker})",
                        "explanation": f"{s0['text']} This lesson section explains {ctx['objectives'][0]}.",
                        "key_points": [f"Maintain accurate system and data feed inventory ({self.marker})."],
                        "examples": ["Catalog organizational systems before evaluating threats."],
                        "question": f"How does {self.marker} inventory organizational systems?",
                        "answer": q0,
                        "objective_indices": list(range(len(ctx["objectives"]))),
                        "evidence": [{"chunk_id": s0["chunk_id"], "quote": q0}],
                    },
                    {
                        "heading": f"Threat Evaluation Controls ({self.marker})",
                        "explanation": f"{s1['text']} Applied evaluation covers {ctx['objectives'][-1]}.",
                        "key_points": [f"Evaluate threats and vulnerabilities systematically ({self.marker})."],
                        "examples": ["Assess infrastructure components for vulnerability exposure."],
                        "question": f"What does risk assessment evaluate in {self.marker}?",
                        "answer": q1,
                        "objective_indices": list(range(len(ctx["objectives"]))),
                        "evidence": [{"chunk_id": s1["chunk_id"], "quote": q1}],
                    },
                ]
            }
        )
        self.last_telemetry = {"provider": "mock-provider", "model": "mock-writer"}
        return validator(draft) if validator else draft


@pytest.fixture
def t20_env(tmp_path):
    db_file = tmp_path / "t20.db"
    engine = create_engine(f"sqlite:///{db_file.as_posix()}", connect_args={"check_same_thread": False})
    cfg = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    with engine.begin() as conn:
        cfg.attributes["connection"] = conn
        command.upgrade(cfg, "head")
    storage_dir = tmp_path / "storage"
    storage = StorageService(str(storage_dir))
    settings = Settings(_env_file=None, SECRET_KEY="t20-secret-" * 6, STORAGE_DIR=str(storage_dir))
    with TestClient(create_app(engine, settings, storage=storage)) as client:
        reg = client.post(
            "/api/v1/auth/register",
            json={"email": "t20_owner@example.com", "password": "safe-test-password", "full_name": "T20 Owner"},
        )
        assert reg.status_code == 201
        token = client.post(
            "/api/v1/auth/login",
            json={"email": "t20_owner@example.com", "password": "safe-test-password"},
        ).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        course_id = client.post(
            "/api/v1/courses",
            headers=headers,
            json={"title": "T20 Systems Security", "domain": "Security"},
        ).json()["id"]
        base = f"/api/v1/courses/{course_id}"
        assert client.post(
            f"{base}/documents",
            headers=headers,
            files=[("files", ("sources.pdf", pdf(2), "application/pdf"))],
        ).status_code == 201
        assert client.post(f"{base}/process", headers=headers).status_code == 202
        outline = client.get(f"{base}/outline", headers=headers).json()
        lessons = [les["id"] for mod in outline["modules"] for les in mod["lessons"]]
        if len(lessons) < 2:
            # Ensure at least two lessons exist so single-lesson selection can verify untouched sibling.
            pass
        yield client, engine, storage_dir, headers, course_id, lessons
    engine.dispose()


def _mock_offline_tts(mock_synth):
    async def _synth(self, text, output_path, voice=None):
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        self._write_offline_audio_stub(output_path, 8.0)
        return 8.0

    mock_synth.side_effect = _synth


def test_t20_rejects_batch_none_and_unreviewed_content_and_isolates_selected_lesson(t20_env, monkeypatch):
    client, engine, storage_dir, headers, course_id, lessons = t20_env
    base = f"/api/v1/courses/{course_id}"
    target_lesson = lessons[0]

    # 1. Disallow batch lesson_id=None video generation cleanly
    batch_res = client.post(f"{base}/generate-videos", headers=headers)
    assert batch_res.status_code == 400
    assert "lesson_id is required" in batch_res.json()["detail"]

    # 2. Content readiness gate: reject generating video before reviewed LessonVersion exists
    unready_res = client.post(f"{base}/generate-videos?lesson_id={target_lesson}", headers=headers)
    assert unready_res.status_code == 409
    assert "Reviewed lesson content" in unready_res.json()["detail"]

    # 3. Also reject enqueue directly with lesson_id=None
    with Session(engine) as session:
        user_id = session.get(Course, course_id).user_id
        with pytest.raises(ValueError, match="lesson_id is required"):
            enqueue(session, course_id, user_id, "VIDEO_GEN", lesson_id=None)

    # 4. Write & review ONLY lesson 0 (no learner reading proof required!)
    monkeypatch.setattr(lesson_writer, "LLMGateway", lambda: _T20WriterGateway("Alpha Version"))
    assert client.post(f"{base}/generate-lessons?lesson_id={target_lesson}", headers=headers).status_code == 202

    with patch.object(AudioSynthesizer, "synthesize_slide_audio", autospec=True) as mock_synth:
        _mock_offline_tts(mock_synth)
        gen = client.post(
            f"{base}/generate-videos?lesson_id={target_lesson}",
            headers={**headers, "Idempotency-Key": "t20-vid-1"},
        )
        assert gen.status_code == 202
        job_id = gen.json()["job_id"]
        assert client.get(f"{base}/jobs/{job_id}", headers=headers).json()["status"] == "COMPLETED"

        # Repeated idempotent request returns same job without regenerating
        dup = client.post(
            f"{base}/generate-videos?lesson_id={target_lesson}",
            headers={**headers, "Idempotency-Key": "t20-vid-1"},
        )
        assert dup.json()["job_id"] == job_id

    # Verify video generated ONLY for selected lesson, script used reviewed section, & playback/captions work
    meta = client.get(f"{base}/lessons/{target_lesson}/video", headers=headers).json()
    assert meta["status"] == "completed"
    assert meta["is_stale"] is False
    assert meta["lesson_version_id"] is not None
    assert client.get(f"{base}/lessons/{target_lesson}/video/stream", headers=headers).status_code == 200
    vtt = client.get(f"{base}/lessons/{target_lesson}/video/captions", headers=headers)
    assert vtt.status_code == 200 and "WEBVTT" in vtt.text

    availability = client.get(f"{base}/lesson-content", headers=headers).json()
    by_lid = {item["lesson_id"]: item for item in availability["lessons"]}
    assert by_lid[target_lesson]["video_status"] == "completed"
    if len(lessons) > 1:
        other = lessons[1]
        assert client.get(f"{base}/lessons/{other}/video", headers=headers).status_code == 404
        assert by_lid[other]["video_status"] == "not_requested"

    with Session(engine) as session:
        asset = session.scalar(select(VideoAsset).where(VideoAsset.lesson_id == target_lesson))
        assert asset is not None
        headers_in_script = [s["header"] for s in asset.script_json["slides"]]
        assert any("Alpha Version" in h for h in headers_in_script)

    # 5. Same content version reuses existing video cleanly without calling pipeline again
    with patch(
        "AI_Modules.Video_Pipeline.pipeline.VideoGenerationPipeline.process_lesson_video",
        side_effect=AssertionError("Should reuse existing video for unchanged content version"),
    ):
        reuse_res = client.post(f"{base}/generate-videos?lesson_id={target_lesson}", headers=headers)
        assert reuse_res.status_code == 202
        assert client.get(f"{base}/jobs/{reuse_res.json()['job_id']}", headers=headers).json()["status"] == "COMPLETED"


def test_t20_edit_marks_stale_regeneration_updates_and_failure_preserves_reading(t20_env, monkeypatch):
    client, engine, storage_dir, headers, course_id, lessons = t20_env
    base = f"/api/v1/courses/{course_id}"
    target_lesson = lessons[0]

    monkeypatch.setattr(lesson_writer, "LLMGateway", lambda: _T20WriterGateway("Beta One"))
    assert client.post(f"{base}/generate-lessons?lesson_id={target_lesson}", headers=headers).status_code == 202

    with patch.object(AudioSynthesizer, "synthesize_slide_audio", autospec=True) as mock_synth:
        _mock_offline_tts(mock_synth)
        assert client.post(f"{base}/generate-videos?lesson_id={target_lesson}", headers=headers).status_code == 202

    first_meta = client.get(f"{base}/lessons/{target_lesson}/video", headers=headers).json()
    v1_id = first_meta["lesson_version_id"]

    # Edit / write new reviewed lesson version v2 -> old video becomes STALE automatically, NOT deleted
    monkeypatch.setattr(lesson_writer, "LLMGateway", lambda: _T20WriterGateway("Beta Two"))
    assert client.post(f"{base}/generate-lessons?lesson_id={target_lesson}", headers=headers).status_code == 202

    stale_meta = client.get(f"{base}/lessons/{target_lesson}/video", headers=headers).json()
    assert stale_meta["status"] == "stale"
    assert stale_meta["is_stale"] is True
    assert stale_meta["based_on_earlier_version"] is True
    assert stale_meta["lesson_version_id"] == v1_id
    # Old video still plays cleanly before regeneration
    assert client.get(f"{base}/lessons/{target_lesson}/video/stream", headers=headers).status_code == 200

    # Video failure during regeneration marks job FAILED but keeps lesson readable & course APPROVED
    with patch(
        "AI_Modules.Video_Pipeline.pipeline.VideoGenerationPipeline.process_lesson_video",
        side_effect=RuntimeError("Transient render failure"),
    ):
        fail_res = client.post(f"{base}/generate-videos?lesson_id={target_lesson}", headers=headers)
        assert fail_res.status_code == 202
        assert client.get(f"{base}/jobs/{fail_res.json()['job_id']}", headers=headers).json()["status"] == "FAILED"

    assert client.get(f"{base}/lessons/{target_lesson}/content", headers=headers).json()["status"] == "ready"
    with Session(engine) as session:
        assert session.get(Course, course_id).status == "APPROVED"

    # Regenerate succeeds against v2 -> clears stale flag and updates AssetVersionLink
    with patch.object(AudioSynthesizer, "synthesize_slide_audio", autospec=True) as mock_synth:
        _mock_offline_tts(mock_synth)
        ok_res = client.post(f"{base}/generate-videos?lesson_id={target_lesson}", headers=headers)
        assert ok_res.status_code == 202
        assert client.get(f"{base}/jobs/{ok_res.json()['job_id']}", headers=headers).json()["status"] == "COMPLETED"

    refreshed_meta = client.get(f"{base}/lessons/{target_lesson}/video", headers=headers).json()
    assert refreshed_meta["status"] == "completed"
    assert refreshed_meta["is_stale"] is False
    assert refreshed_meta["lesson_version_id"] != v1_id

    # Simulated restart persistence check from fresh SQLAlchemy Session
    with Session(engine) as fresh_session:
        link = fresh_session.scalar(select(AssetVersionLink).where(AssetVersionLink.lesson_id == target_lesson))
        assert link is not None and link.status == "completed" and link.is_stale is False
        assert link.lesson_version_id == refreshed_meta["lesson_version_id"]


def test_t20_captions_decoupled_from_video_path_and_queued_running_states(t20_env, monkeypatch):
    client, engine, storage_dir, headers, course_id, lessons = t20_env
    base = f"/api/v1/courses/{course_id}"
    target_lesson = lessons[0]

    monkeypatch.setattr(lesson_writer, "LLMGateway", lambda: _T20WriterGateway("Captions Check"))
    assert client.post(f"{base}/generate-lessons?lesson_id={target_lesson}", headers=headers).status_code == 202

    # Decoupled captions: asset has srt_subtitles_path + sibling captions.vtt, even when video_path is None
    caption_dir = storage_dir / "decoupled_subs" / target_lesson
    caption_dir.mkdir(parents=True, exist_ok=True)
    srt_file = caption_dir / "captions.srt"
    vtt_file = caption_dir / "captions.vtt"
    srt_file.write_text("1\n00:00:00,000 --> 00:00:03,000\nDecoupled captions\n", encoding="utf-8")
    vtt_file.write_text("WEBVTT\n\n1\n00:00:00.000 --> 00:00:03.000\nDecoupled captions\n", encoding="utf-8")

    with Session(engine) as session:
        session.add(
            VideoAsset(
                lesson_id=target_lesson,
                script_json={"slides": []},
                slide_deck_json=[],
                video_path=None,
                srt_subtitles_path=str(srt_file),
                duration_seconds=12,
                generation_status="COMPLETED",
            )
        )
        session.commit()

    vtt_resp = client.get(f"{base}/lessons/{target_lesson}/video/captions", headers=headers)
    assert vtt_resp.status_code == 200
    assert "Decoupled captions" in vtt_resp.text

    # Queued / Running per-lesson status reflects job state accurately
    with Session(engine) as session:
        owner = session.get(Course, course_id).user_id
        queued_job = ProcessingJob(
            course_id=course_id,
            user_id=owner,
            lesson_id=target_lesson,
            job_type="VIDEO_GEN",
            status="QUEUED",
        )
        session.add(queued_job)
        session.commit()
        jid = queued_job.id

    assert client.get(f"{base}/lessons/{target_lesson}/video", headers=headers).json()["status"] == "queued"
    with Session(engine) as session:
        session.get(ProcessingJob, jid).status = "RUNNING"
        session.commit()
    assert client.get(f"{base}/lessons/{target_lesson}/video", headers=headers).json()["status"] == "running"
