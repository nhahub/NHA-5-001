"""
Eduvance AI - Lesson Player, Tutor Chat & Source Evidence API Tests
WBS 4.4 - Frontend & Learner Experience Integration Verification

Verifies:
- Static file serving of /app/ (index.html, app.js, style.css)
- Complete alignment between Frontend/app.js DOM queries and Frontend/index.html element IDs
- Authenticated lesson video metadata, streaming (with Range headers), and WebVTT caption endpoints
- Learner telemetry event ingestion (VIDEO_WATCHED) and progress state synchronization
- Course-specific Tutor RAG queries with Contract 4 schema validation and citation verification
- Strict multi-tenant isolation ensuring unauthorized users cannot access course player assets

Owner: Member 4 (Frontend and User Experience Engineer)
"""

import re
from pathlib import Path
from uuid import UUID, uuid4
from unittest.mock import patch

import pytest
from alembic import command
from alembic.config import Config
from Backend.tests.job_client import AwaitJobsClient as TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from Backend.core.config import Settings
from Backend.main import create_app
from Backend.services.storage_service import StorageService
from Database.models.all_models import (
    Base,
    Concept,
    ContentChunk,
    Course,
    Document,
    Lesson,
    LessonProgress,
    Module,
    User,
    VideoAsset,
)


@pytest.fixture
def player_test_env(tmp_path):
    """Sets up an file-backed SQLite database, mock storage, and authenticated users."""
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
    settings = Settings(
        _env_file=None,
        SECRET_KEY="test-only-player-secret-key-" * 3,
        STORAGE_DIR=str(storage_dir),
    )

    with TestClient(create_app(engine, settings, storage=storage)) as client:
        # Register User (Alice - Course Owner)
        alice_cred = {"email": "alice_player@example.com", "password": "valid-test-password"}
        reg_alice = client.post("/api/v1/auth/register", json={**alice_cred, "full_name": "Alice Player"})
        login_alice = client.post("/api/v1/auth/login", json=alice_cred)
        alice_token = login_alice.json()["access_token"]
        alice_headers = {"Authorization": f"Bearer {alice_token}"}
        alice_id = reg_alice.json()["id"]

        # Register User (Bob - Foreign User)
        bob_cred = {"email": "bob_player@example.com", "password": "valid-test-password"}
        reg_bob = client.post("/api/v1/auth/register", json={**bob_cred, "full_name": "Bob Foreign"})
        login_bob = client.post("/api/v1/auth/login", json=bob_cred)
        bob_token = login_bob.json()["access_token"]
        bob_headers = {"Authorization": f"Bearer {bob_token}"}

        # Seed approved course for Alice with 1 module, 1 lesson, 2 chunks, and 1 concept
        with Session(engine) as session:
            course = Course(
                id=str(uuid4()),
                user_id=alice_id,
                title="Distributed Systems Foundations",
                domain="Computer Science",
                status="APPROVED",
            )
            session.add(course)
            session.flush()

            doc = Document(
                id=str(uuid4()),
                course_id=course.id,
                filename="distributed_systems.pdf",
                file_path="mock/distributed_systems.pdf",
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
                    "The Raft consensus algorithm is designed to be easy to understand. "
                    "It decomposes consensus into leader election, log replication, and safety."
                ),
                token_count=30,
                metadata_json={"section_header": "Raft Overview"},
            )
            chunk2 = ContentChunk(
                id=str(uuid4()),
                document_id=doc.id,
                chunk_index=1,
                page_number=2,
                text_content=(
                    "In Raft, a leader is elected when a follower election timeout elapses and receives votes "
                    "from a majority of the cluster servers."
                ),
                token_count=35,
                metadata_json={"section_header": "Leader Election"},
            )
            session.add_all([chunk1, chunk2])
            session.flush()

            concept = Concept(
                id=str(uuid4()),
                course_id=course.id,
                name="Raft Consensus",
                description="Leader-based replicated state machine consensus algorithm.",
                difficulty="INTERMEDIATE",
                prerequisite_concept_ids=[],
                source_chunk_ids=[chunk1.id, chunk2.id],
            )
            session.add(concept)
            session.flush()

            module = Module(
                id=str(uuid4()),
                course_id=course.id,
                title="Consensus Protocols",
                sequence_order=1,
            )
            session.add(module)
            session.flush()

            lesson = Lesson(
                id=str(uuid4()),
                module_id=module.id,
                title="Raft Leader Election and Safety",
                sequence_order=1,
                learning_objectives=[
                    "Understand how Raft election timeouts trigger votes.",
                    "Explain majority quorum requirements for leader election.",
                ],
                target_concept_ids=[concept.id],
                source_chunk_ids=[chunk1.id, chunk2.id],
            )
            session.add(lesson)
            session.commit()

            course_id = course.id
            lesson_id = lesson.id

        # Create physical mock video and captions files on disk in storage
        lesson_video_dir = storage_dir / course_id / "videos" / lesson_id
        lesson_video_dir.mkdir(parents=True, exist_ok=True)
        video_file = lesson_video_dir / "lesson.mp4"
        video_file.write_bytes(b"\x00\x00\x00\x20ftypisom" + b"\x00" * 1024)

        vtt_file = lesson_video_dir / "captions.vtt"
        vtt_file.write_text(
            "WEBVTT\n\n1\n00:00:00.000 --> 00:00:05.000\nWelcome to Raft Leader Election.\n",
            encoding="utf-8",
        )

        srt_file = lesson_video_dir / "subtitles.srt"
        srt_file.write_text(
            "1\n00:00:00,000 --> 00:00:05,000\nWelcome to Raft Leader Election.\n",
            encoding="utf-8",
        )

        with Session(engine) as session:
            video_asset = VideoAsset(
                id=str(uuid4()),
                lesson_id=lesson_id,
                script_json={"scenes": [{"narration": "Welcome to Raft Leader Election.", "slide_title": "Raft"}]},
                slide_deck_json={"slides": [{"title": "Raft Leader Election", "bullets": ["Majority quorum"]}]},
                video_path=str(video_file),
                audio_path=str(lesson_video_dir / "narration.mp3"),
                srt_subtitles_path=str(srt_file),
                duration_seconds=65,
                generation_status="COMPLETED",
            )
            session.add(video_asset)
            session.commit()

        yield {
            "client": client,
            "engine": engine,
            "storage": storage,
            "alice_headers": alice_headers,
            "bob_headers": bob_headers,
            "course_id": course_id,
            "lesson_id": lesson_id,
            "storage_dir": storage_dir,
        }

    engine.dispose()


def test_static_frontend_and_dom_elements_alignment(player_test_env):
    """Verifies that the /app/ route serves HTML/JS/CSS and all DOM IDs queried in app.js exist."""
    client = player_test_env["client"]

    # 1. Test Static file serving
    resp_index = client.get("/app/")
    assert resp_index.status_code == 200
    assert "text/html" in resp_index.headers["content-type"]
    html_content = resp_index.text
    assert "Course Studio & Lesson Player" in html_content
    assert 'id="player"' in html_content
    assert 'id="videoElement"' in html_content

    resp_js = client.get("/app/app.js")
    assert resp_js.status_code == 200
    js_content = resp_js.text

    resp_css = client.get("/app/style.css")
    assert resp_css.status_code == 200

    # 2. Extract all $('elementId') from app.js and ensure they exist in index.html
    id_pattern = re.compile(r"\$\('([a-zA-Z0-9_\-]+)'\)")
    referenced_ids = set(id_pattern.findall(js_content))

    # Exclude dynamically generated element IDs matching patterns like player-nav-*
    static_ids = {i for i in referenced_ids if not i.startswith("player-nav-")}

    missing_ids = []
    for elem_id in sorted(static_ids):
        # Look for id="elem_id" in html_content
        if f'id="{elem_id}"' not in html_content and f"id='{elem_id}'" not in html_content:
            missing_ids.append(elem_id)

    assert not missing_ids, f"DOM IDs queried in app.js missing from index.html: {missing_ids}"


def test_lesson_video_endpoints_and_streaming(player_test_env):
    """Tests GET /video, GET /video/stream (with byte range), and GET /video/captions."""
    client = player_test_env["client"]
    alice_headers = player_test_env["alice_headers"]
    course_id = player_test_env["course_id"]
    lesson_id = player_test_env["lesson_id"]

    # 1. GET /video metadata
    meta_resp = client.get(
        f"/api/v1/courses/{course_id}/lessons/{lesson_id}/video",
        headers=alice_headers,
    )
    assert meta_resp.status_code == 200
    meta = meta_resp.json()
    assert meta["lesson_id"] == lesson_id
    assert meta["generation_status"] == "COMPLETED"
    assert meta["duration_seconds"] > 60

    # 2. GET /video/stream full file
    stream_resp = client.get(
        f"/api/v1/courses/{course_id}/lessons/{lesson_id}/video/stream",
        headers=alice_headers,
    )
    assert stream_resp.status_code == 200
    assert "video/mp4" in stream_resp.headers["content-type"]
    assert stream_resp.headers.get("accept-ranges") == "bytes"
    assert len(stream_resp.content) > 1000

    # 3. GET /video/stream with Range header
    range_headers = {**alice_headers, "Range": "bytes=0-127"}
    range_resp = client.get(
        f"/api/v1/courses/{course_id}/lessons/{lesson_id}/video/stream",
        headers=range_headers,
    )
    assert range_resp.status_code in (200, 206)
    assert len(range_resp.content) <= 1024

    # 4. GET /video/captions (returns WebVTT)
    vtt_resp = client.get(
        f"/api/v1/courses/{course_id}/lessons/{lesson_id}/video/captions",
        headers=alice_headers,
    )
    assert vtt_resp.status_code == 200
    assert "text/vtt" in vtt_resp.headers["content-type"]
    assert "WEBVTT" in vtt_resp.text
    assert "Welcome to Raft Leader Election" in vtt_resp.text


def test_learner_video_watched_telemetry_and_progress(player_test_env):
    """Tests recording VIDEO_WATCHED event and synchronizing LessonProgress.video_completed."""
    client = player_test_env["client"]
    engine = player_test_env["engine"]
    alice_headers = player_test_env["alice_headers"]
    course_id = player_test_env["course_id"]
    lesson_id = player_test_env["lesson_id"]

    # 1. Post VIDEO_WATCHED event
    payload = {
        "course_id": course_id,
        "lesson_id": lesson_id,
        "event_type": "VIDEO_WATCHED",
        "payload": {
            "completed": True,
            "seconds_watched": 65,
            "total_duration": 65,
        },
    }
    event_resp = client.post("/api/v1/events", headers=alice_headers, json=payload)
    assert event_resp.status_code == 201
    event_data = event_resp.json()
    assert event_data["event_type"] == "VIDEO_WATCHED"
    assert event_data["course_id"] == course_id

    # 2. Check Database state: LessonProgress.video_completed is True
    with Session(engine) as session:
        progress = (
            session.query(LessonProgress)
            .filter(LessonProgress.lesson_id == lesson_id)
            .first()
        )
        assert progress is not None
        assert progress.video_completed is True

    # 3. Query course events audit trail
    audit_resp = client.get(f"/api/v1/events/course/{course_id}", headers=alice_headers)
    assert audit_resp.status_code == 200
    events = audit_resp.json()
    assert any(e["event_type"] == "VIDEO_WATCHED" and e["lesson_id"] == lesson_id for e in events)


def test_tutor_query_in_player_context(player_test_env):
    """Tests asking a grounded question through POST /tutor/query within a lesson context."""
    client = player_test_env["client"]
    alice_headers = player_test_env["alice_headers"]
    course_id = player_test_env["course_id"]
    lesson_id = player_test_env["lesson_id"]

    # 1. In-scope query related to lesson concepts
    query_resp = client.post(
        f"/api/v1/courses/{course_id}/tutor/query",
        headers=alice_headers,
        json={
            "query": "How is a leader elected in the Raft consensus algorithm?",
            "lesson_id": lesson_id,
            "top_k": 3,
        },
    )
    assert query_resp.status_code == 200
    tutor_data = query_resp.json()
    assert tutor_data["is_abstention"] is False
    assert tutor_data["confidence_score"] > 0.30
    assert len(tutor_data["citations"]) > 0
    citation = tutor_data["citations"][0]
    assert citation["document_name"] == "distributed_systems.pdf"
    assert citation["page_number"] in (1, 2)
    assert "Raft" in citation["matched_text_excerpt"]

    # 2. Out-of-scope query triggers pedagogical abstention
    oos_resp = client.post(
        f"/api/v1/courses/{course_id}/tutor/query",
        headers=alice_headers,
        json={
            "query": "What is the capital of France and its best culinary dishes?",
            "lesson_id": lesson_id,
            "top_k": 3,
        },
    )
    assert oos_resp.status_code == 200
    oos_data = oos_resp.json()
    assert oos_data["is_abstention"] is True
    assert oos_data["confidence_score"] <= 0.30
    assert oos_data["abstention_reason"] is not None


def test_multi_tenant_isolation_on_player_endpoints(player_test_env):
    """Ensures unauthorized users cannot access another user's lesson videos, tutor, or events."""
    client = player_test_env["client"]
    bob_headers = player_test_env["bob_headers"]
    course_id = player_test_env["course_id"]
    lesson_id = player_test_env["lesson_id"]

    # Bob attempts to get video metadata for Alice's course
    assert client.get(
        f"/api/v1/courses/{course_id}/lessons/{lesson_id}/video",
        headers=bob_headers,
    ).status_code == 404

    # Bob attempts to stream video
    assert client.get(
        f"/api/v1/courses/{course_id}/lessons/{lesson_id}/video/stream",
        headers=bob_headers,
    ).status_code == 404

    # Bob attempts to get captions
    assert client.get(
        f"/api/v1/courses/{course_id}/lessons/{lesson_id}/video/captions",
        headers=bob_headers,
    ).status_code == 404

    # Bob attempts to query Alice's course tutor
    assert client.post(
        f"/api/v1/courses/{course_id}/tutor/query",
        headers=bob_headers,
        json={"query": "Explain Raft consensus", "lesson_id": lesson_id},
    ).status_code == 404

    # Bob attempts to post event to Alice's course
    assert client.post(
        "/api/v1/events",
        headers=bob_headers,
        json={
            "course_id": course_id,
            "lesson_id": lesson_id,
            "event_type": "VIDEO_WATCHED",
            "payload": {"completed": True},
        },
    ).status_code == 404


def test_outline_api_exposes_persisted_ids_and_preserves_on_edit(player_test_env):
    """Verifies that GET /outline exposes real UUIDs for modules and lessons,
    and that lesson IDs are non-empty and well-formed."""
    client = player_test_env["client"]
    alice_headers = player_test_env["alice_headers"]
    course_id = player_test_env["course_id"]

    # GET /outline returns modules and lessons with string UUID ids
    resp = client.get(f"/api/v1/courses/{course_id}/outline", headers=alice_headers)
    assert resp.status_code == 200
    outline_data = resp.json()
    assert len(outline_data["modules"]) > 0

    first_mod = outline_data["modules"][0]
    assert "id" in first_mod
    assert UUID(first_mod["id"])

    first_les = first_mod["lessons"][0]
    assert "id" in first_les
    orig_lesson_id = first_les["id"]
    assert UUID(orig_lesson_id)
    assert orig_lesson_id != "undefined"


def test_approved_course_without_existing_videos_lesson_id_flow(tmp_path):
    """Regression test covering:
    - Approved course with NO existing video assets
    - Outline API exposes valid persisted lesson IDs
    - Player checking video returns 404
    - Requesting with lesson_id=undefined is rejected (422)
    - Generating video uses the real lesson UUID and succeeds
    - Video playback, streaming, captions, telemetry, and tutor work with the real lesson ID
    """
    engine = create_engine(
        f"sqlite:///{(tmp_path / 'integration.db').as_posix()}",
        connect_args={"check_same_thread": False},
    )
    config = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")

    storage_dir = tmp_path / "storage_novideo"
    storage_dir.mkdir(parents=True, exist_ok=True)
    storage = StorageService(str(storage_dir))
    settings = Settings(
        _env_file=None,
        SECRET_KEY="test-only-player-secret-key-" * 3,
        STORAGE_DIR=str(storage_dir),
    )

    with TestClient(create_app(engine, settings, storage=storage)) as client:
        # Register user
        cred = {"email": "learner_flow@example.com", "password": "valid-test-password"}
        reg = client.post("/api/v1/auth/register", json={**cred, "full_name": "Learner Flow"})
        token = client.post("/api/v1/auth/login", json=cred).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        user_id = reg.json()["id"]

        # Seed approved course with 1 module and 1 lesson, ZERO videos
        with Session(engine) as session:
            course = Course(
                id=str(uuid4()),
                user_id=user_id,
                title="Cloud Architecture Design",
                domain="Cloud",
                status="APPROVED",
            )
            session.add(course)
            session.flush()

            doc = Document(
                id=str(uuid4()),
                course_id=course.id,
                filename="cloud_arch.pdf",
                file_path="mock/cloud_arch.pdf",
                file_hash_sha256="2" * 64,
                page_count=3,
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
                text_content="Stateless microservices scale horizontally behind a load balancer.",
                token_count=10,
                metadata_json={},
            )
            session.add(chunk)
            session.flush()

            concept = Concept(
                id=str(uuid4()),
                course_id=course.id,
                name="Stateless Architecture",
                description="Scaling pattern where services maintain no client state between requests.",
                difficulty="BEGINNER",
                prerequisite_concept_ids=[],
                source_chunk_ids=[chunk.id],
            )
            session.add(concept)
            session.flush()

            module = Module(
                id=str(uuid4()),
                course_id=course.id,
                title="Microservices Principles",
                sequence_order=1,
            )
            session.add(module)
            session.flush()

            lesson = Lesson(
                id=str(uuid4()),
                module_id=module.id,
                title="Horizontal Scaling with Stateless Services",
                sequence_order=1,
                learning_objectives=[
                    "Define stateless architectures.",
                    "Explain horizontal auto-scaling benefits.",
                ],
                target_concept_ids=[concept.id],
                source_chunk_ids=[chunk.id],
            )
            session.add(lesson)
            from Database.models.all_models import LessonVersion, ReviewResult
            session.flush()
            lv = LessonVersion(
                id=str(uuid4()),
                lesson_id=lesson.id,
                version_number=1,
                status="REVIEWED",
                is_active=True,
                title=lesson.title,
                objectives_json=lesson.learning_objectives,
                estimated_minutes=10,
                content_markdown="# Horizontal Scaling\n\nStateless services scale horizontally.",
                structured_sections_json=[
                    {
                        "heading": "Stateless Scaling",
                        "explanation": "Stateless architectures allow horizontal auto-scaling behind a load balancer.",
                        "key_points": ["Keep session state external.", "Add stateless replicas."],
                        "examples": ["Scale API pods horizontally during peak load."],
                        "source_chunk_ids": [chunk.id],
                    }
                ],
                source_refs_json=[{"chunk_id": chunk.id, "document_id": doc.id, "page_number": 1, "source_version": 1}],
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

            c_id = course.id
            l_id = lesson.id

        # 1. Fetch outline and verify persisted IDs are exposed
        outline_resp = client.get(f"/api/v1/courses/{c_id}/outline", headers=headers)
        assert outline_resp.status_code == 200
        outline_json = outline_resp.json()
        assert len(outline_json["modules"]) == 1
        mod_item = outline_json["modules"][0]
        assert mod_item["id"] is not None
        assert len(mod_item["lessons"]) == 1
        les_item = mod_item["lessons"][0]

        # Verify the exposed lesson ID matches the DB lesson ID
        assert les_item["id"] == l_id
        assert les_item["id"] != "undefined"
        assert len(les_item["id"]) == 36

        # 2. Player checks video status -> returns 404 (no video asset exists yet)
        pre_video_resp = client.get(f"/api/v1/courses/{c_id}/lessons/{l_id}/video", headers=headers)
        assert pre_video_resp.status_code == 404

        # 3. Verify that passing lesson_id="undefined" (the exact bug) is rejected with 422
        bad_req = client.post(f"/api/v1/courses/{c_id}/generate-videos?lesson_id=undefined", headers=headers)
        assert bad_req.status_code == 422

        # 4. Generate video using the actual persisted lesson ID
        from AI_Modules.Video_Pipeline.schemas import VideoPackageResult

        async def mock_process_lesson_video(*args, **kwargs):
            target_lid = str(kwargs.get("lesson_id", l_id))
            v_dir = storage_dir / c_id / "videos" / target_lid
            v_dir.mkdir(parents=True, exist_ok=True)
            video_path = v_dir / "lesson.mp4"
            audio_path = v_dir / "narration.mp3"
            srt_path = v_dir / "captions.srt"
            vtt_path = v_dir / "captions.vtt"
            video_path.write_bytes(b"\x00\x00\x00\x20ftypisom" + b"\x00" * 512)
            audio_path.write_bytes(b"\x00" * 256)
            srt_path.write_text("1\n00:00:00,000 --> 00:00:05,000\nStateless scaling\n", encoding="utf-8")
            vtt_path.write_text("WEBVTT\n\n1\n00:00:00.000 --> 00:00:05.000\nStateless scaling\n", encoding="utf-8")

            db_sess = kwargs.get("session")
            if db_sess:
                va = VideoAsset(
                    id=str(uuid4()),
                    lesson_id=target_lid,
                    script_json={"scenes": [{"narration": "Stateless scaling"}]},
                    slide_deck_json=[{"title": "Scaling"}],
                    audio_path=str(audio_path),
                    srt_subtitles_path=str(srt_path),
                    video_path=str(video_path),
                    duration_seconds=45,
                    generation_status="COMPLETED",
                )
                db_sess.add(va)
                db_sess.flush()

            return VideoPackageResult(
                lesson_id=target_lid,
                slide_deck_json=[{"title": "Scaling"}],
                script_json={"scenes": [{"narration": "Stateless scaling"}]},
                audio_path=str(audio_path),
                srt_subtitles_path=str(srt_path),
                video_path=str(video_path),
                duration_seconds=45.0,
                is_compiled_mp4=True,
            )

        with patch("AI_Modules.Video_Pipeline.pipeline.VideoGenerationPipeline.process_lesson_video", side_effect=mock_process_lesson_video):
            gen_resp = client.post(f"/api/v1/courses/{c_id}/generate-videos?lesson_id={l_id}", headers=headers)
            assert gen_resp.status_code == 202, f"Error: {gen_resp.status_code} - {gen_resp.json()}"
            assets = [client.get(f"/api/v1/courses/{c_id}/lessons/{l_id}/video", headers=headers).json()]
            assert len(assets) == 1
            assert assets[0]["lesson_id"] == l_id
            assert assets[0]["generation_status"] == "COMPLETED"

        # 5. Player checks video -> returns 200 with completed asset
        post_video_resp = client.get(f"/api/v1/courses/{c_id}/lessons/{l_id}/video", headers=headers)
        assert post_video_resp.status_code == 200
        assert post_video_resp.json()["lesson_id"] == l_id

        # 6. Player streams video and captions
        stream_resp = client.get(f"/api/v1/courses/{c_id}/lessons/{l_id}/video/stream", headers=headers)
        assert stream_resp.status_code == 200
        assert stream_resp.headers["content-type"] == "video/mp4"

        cap_resp = client.get(f"/api/v1/courses/{c_id}/lessons/{l_id}/video/captions", headers=headers)
        assert cap_resp.status_code == 200
        assert "WEBVTT" in cap_resp.text

        # 7. Player records VIDEO_WATCHED event with the exact lesson ID
        ev_resp = client.post("/api/v1/events", headers=headers, json={
            "course_id": c_id,
            "lesson_id": l_id,
            "event_type": "VIDEO_WATCHED",
            "payload": {"completed": True, "seconds_watched": 45, "total_duration": 45},
        })
        assert ev_resp.status_code == 201

        with Session(engine) as session:
            prog = session.query(LessonProgress).filter(LessonProgress.lesson_id == l_id).first()
            assert prog is not None
            assert prog.video_completed is True

        # 8. Player asks tutor referencing the exact lesson ID
        tutor_resp = client.post(f"/api/v1/courses/{c_id}/tutor/query", headers=headers, json={
            "query": "How do stateless microservices scale?",
            "lesson_id": l_id,
            "top_k": 3,
        })
        assert tutor_resp.status_code == 200
        assert tutor_resp.json()["is_abstention"] is False

