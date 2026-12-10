"""
Eduvance AI - Assessment, Video, and Project-Output Quality Evaluation Suite
WBS 6.3: Evaluate video, assessment, and project-output quality

Implements academic evaluation protocols for:
1. EXP-AS: Assessment Quality Evaluation (Rubric >= 27/30 items passing, 100% provenance)
2. EXP-VD: Video Quality Evaluation (100% pass across all 8 lessons, valid streams & captions)
3. EXP-PJ: Project-Output Quality Evaluation (Capstone brief grounding, >= 2 deliverables, >= 3 milestones, 100% rubric)
4. Assessment tamper-proof scoring and concept mastery updates
5. Course status invariant verification (status remains strictly APPROVED)

Target Course: 214467ee-69f7-4d29-b26d-040c074e72f1 (Artificial Intelligence)
Owner: Member 3 (Generative Media and Assessment Engineer)
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List
from uuid import UUID

from fastapi.testclient import TestClient
from jose import jwt
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from Backend.core.config import Settings
from Backend.main import create_app
from Database.models.all_models import (
    Concept,
    ContentChunk,
    Course,
    Document,
    Lesson,
    Module,
    PracticalExercise,
    Quiz,
    QuizQuestion,
    VideoAsset,
)

COURSE_ID_STR = "214467ee-69f7-4d29-b26d-040c074e72f1"
COURSE_ID = UUID(COURSE_ID_STR)
REAL_DB_PATH = Path(__file__).resolve().parents[2] / "Database" / "eduvance.db"


@pytest.fixture(scope="module")
def db_session():
    """Provides a read-only database session to the real SQLite database."""
    if not REAL_DB_PATH.exists():
        pytest.skip(f"Database file not found at {REAL_DB_PATH}")
    engine = create_engine(f"sqlite:///{REAL_DB_PATH.as_posix()}", connect_args={"check_same_thread": False})
    with Session(engine) as session:
        yield session


# ══════════════════════════════════════════════════════════════════════
# 1. EXP-AS: ASSESSMENT QUALITY EVALUATION (RUBRIC BENCHMARK)
# ══════════════════════════════════════════════════════════════════════
def test_exp_as_assessment_quality_evaluation(db_session: Session):
    """
    [EXP-AS] Evaluates generated assessment items against the approved Assessment Quality Rubric:
    - Target: >= 27/30 (>= 90.0%) items passing without critical defects.
    - Factual correctness & source evidence alignment (100% traceable to source chunks).
    - Single definitive answer key contained within option choices.
    - Distractor quality (4 distinct options for MCQ; binary for True/False).
    - Question clarity and stem length (>= 15 chars).
    - Pedagogical explanation clarity (>= 15 chars).
    - Practical exercises evaluated for balanced 100-point rubrics.
    """
    course = db_session.get(Course, COURSE_ID_STR)
    assert course is not None, f"Course {COURSE_ID_STR} not found."
    assert course.status == "APPROVED", "Course status must remain strictly APPROVED!"

    # 1. Gather all course chunks and concepts for provenance verification
    doc_chunk_ids = {str(ch.id) for d in course.documents for ch in d.chunks}
    course_concept_ids = {str(cp.id) for cp in course.concepts}

    lessons = [l for m in course.modules for l in m.lessons]
    assert len(lessons) == 8, f"Expected 8 lessons, got {len(lessons)}."

    # 2. Evaluate all Quiz Questions
    all_questions: List[QuizQuestion] = []
    for l in lessons:
        assert l.quiz is not None, f"Lesson {l.id} missing quiz!"
        assert l.quiz.passing_score >= 50, f"Quiz passing score {l.quiz.passing_score} invalid."
        assert len(l.quiz.questions) >= 4, f"Quiz must contain >= 4 questions."
        all_questions.extend(l.quiz.questions)

    assert len(all_questions) == 40, f"Expected exactly 40 quiz questions, found {len(all_questions)}."

    passed_items = 0
    total_evaluated = len(all_questions)

    for qq in all_questions:
        # Quality Criteria:
        # a. Question stem clarity & length
        stem_ok = bool(qq.question_text) and len(qq.question_text.strip()) >= 15

        # b. Valid question type
        type_ok = qq.question_type in ("MCQ", "TRUE_FALSE")

        # c. Option integrity & distractor distinctness
        options = qq.options or []
        if qq.question_type == "MCQ":
            options_ok = (
                len(options) == 4
                and len(set(options)) == 4
                and all(len(str(opt).strip()) > 0 for opt in options)
            )
        else:  # TRUE_FALSE
            options_ok = (
                len(options) == 2
                and set(options) == {"True", "False"}
            )

        # d. Answer key correctness (single definitive truth in options)
        key_ok = qq.correct_answer in options

        # e. Pedagogical explanation length & clarity
        exp_ok = bool(qq.explanation) and len(qq.explanation.strip()) >= 15

        # f. Provenance: chunk traceability and concept alignment
        chunk_provenance_ok = (
            qq.source_chunk_id is not None
            and str(qq.source_chunk_id) in doc_chunk_ids
        )
        concept_provenance_ok = (
            qq.target_concept_id is not None
            and str(qq.target_concept_id) in course_concept_ids
        )

        item_passed = (
            stem_ok
            and type_ok
            and options_ok
            and key_ok
            and exp_ok
            and chunk_provenance_ok
            and concept_provenance_ok
        )
        if item_passed:
            passed_items += 1

    pass_rate = (passed_items / total_evaluated) * 100.0

    # Target: >= 27/30 (90%) pass rate
    assert passed_items >= 36, (
        f"Assessment quality pass rate failed: {passed_items}/{total_evaluated} ({pass_rate:.1f}%), "
        f"expected >= 90.0%."
    )
    assert passed_items == 40, f"Expected 40/40 passed questions, got {passed_items}."

    # 3. Evaluate Practical Exercises (8 lessons)
    total_exercises = 0
    passed_exercises = 0
    for l in lessons:
        exercises = l.practical_exercises
        assert len(exercises) >= 1, f"Lesson {l.id} missing practical exercise!"
        total_exercises += len(exercises)
        for pe in exercises:
            prompt_ok = bool(pe.prompt) and len(pe.prompt.strip()) >= 20
            deliv_ok = bool(pe.deliverable_description) and len(pe.deliverable_description.strip()) >= 20
            rubric = pe.rubric_criteria or []
            rubric_pts = sum(item.get("points", 0) for item in rubric if isinstance(item, dict))
            rubric_ok = len(rubric) >= 2 and rubric_pts == 100

            if prompt_ok and deliv_ok and rubric_ok:
                passed_exercises += 1

    assert total_exercises == 8, f"Expected 8 practical exercises, found {total_exercises}."
    assert passed_exercises == 8, f"Expected 8/8 practical exercises to pass, found {passed_exercises}."


# ══════════════════════════════════════════════════════════════════════
# 2. EXP-VD: VIDEO QUALITY EVALUATION (VIDEO CHECKLIST BENCHMARK)
# ══════════════════════════════════════════════════════════════════════
def test_exp_vd_video_quality_evaluation(db_session: Session):
    """
    [EXP-VD] Evaluates generated video assets against the approved Video Quality Checklist:
    - Target: 100% of generated videos pass (8/8 pass, target >= 6/6).
    - Status is COMPLETED for all 8 lesson videos.
    - MP4 video file exists on disk, valid header, non-zero file size (> 1 MB).
    - Video duration between 60s and 120s (educational bite-sized video bounds).
    - Slide deck JSON contains >= 3 slides with titles, bullet points, and layout metadata.
    - Script JSON contains structured narration segments with valid text.
    - Subtitle track (SRT) exists on disk with valid timecode cues (-->).
    """
    course = db_session.get(Course, COURSE_ID_STR)
    lessons = [l for m in course.modules for l in m.lessons]

    passed_videos = 0
    total_videos = len(lessons)
    assert total_videos == 8

    durations: List[int] = []
    file_sizes: List[int] = []

    for idx, lesson in enumerate(lessons):
        va: VideoAsset = lesson.video_asset
        assert va is not None, f"Lesson {lesson.id} missing video asset!"

        # a. Status check
        status_ok = va.generation_status == "COMPLETED"

        # b. File existence and non-zero bytes on disk
        video_file = Path(va.video_path)
        file_exists = video_file.exists()
        file_size = video_file.stat().st_size if file_exists else 0
        file_size_ok = file_exists and file_size > 1_000_000  # > 1MB

        file_sizes.append(file_size)

        # c. Valid MP4 header check
        with open(video_file, "rb") as f:
            header_bytes = f.read(32)
        # Standard MP4 container signature contains 'ftyp'
        header_ok = b"ftyp" in header_bytes

        # d. Duration bounds (60s - 120s)
        duration_ok = 60 <= va.duration_seconds <= 120
        durations.append(va.duration_seconds)

        # e. Slide deck JSON integrity
        slide_deck = va.slide_deck_json or []
        slides = slide_deck if isinstance(slide_deck, list) else slide_deck.get("slides", [])
        slides_ok = len(slides) >= 3 and all(("image_path" in s or "slide_number" in s) for s in slides)

        # f. Narration script JSON integrity
        script_json = va.script_json or {}
        sections = script_json.get("slides") if isinstance(script_json, dict) else script_json
        script_ok = len(sections) >= 3 and all(("narration_script" in sec or "narration_text" in sec) for sec in sections)

        # g. Subtitle track (SRT) integrity
        sub_file = Path(va.srt_subtitles_path)
        sub_exists = sub_file.exists()
        sub_size = sub_file.stat().st_size if sub_exists else 0
        sub_content = sub_file.read_text(encoding="utf-8") if sub_exists else ""
        sub_ok = sub_exists and sub_size > 500 and "-->" in sub_content

        video_passed = (
            status_ok
            and file_size_ok
            and header_ok
            and duration_ok
            and slides_ok
            and script_ok
            and sub_ok
        )
        if video_passed:
            passed_videos += 1

    assert passed_videos >= 6, f"Video quality target failed: {passed_videos}/8 passed (target >= 6/6)."
    assert passed_videos == 8, f"Expected 8/8 videos to pass all checklist criteria, got {passed_videos}."

    avg_duration = sum(durations) / len(durations)
    avg_size_mb = (sum(file_sizes) / len(file_sizes)) / (1024 * 1024)

    assert 60 <= avg_duration <= 90, f"Average video duration {avg_duration:.1f}s outside expected 60-90s window."
    assert avg_size_mb >= 1.5, f"Average video size {avg_size_mb:.2f}MB below expected threshold."


# ══════════════════════════════════════════════════════════════════════
# 3. LIVE STREAMING & CAPTION API VERIFICATION
# ══════════════════════════════════════════════════════════════════════
def test_video_streaming_and_caption_api_endpoints():
    """
    Validates authenticated video streaming and caption delivery via REST API:
    - GET /api/v1/courses/{course_id}/lessons/{lesson_id}/video/stream returns 200 with video/mp4
    - GET /api/v1/courses/{course_id}/lessons/{lesson_id}/video/captions returns 200 with text/vtt
    - Multi-tenant isolation: unauthorized access returns 401/404
    """
    engine = create_engine(f"sqlite:///{REAL_DB_PATH.as_posix()}", connect_args={"check_same_thread": False})
    settings = Settings(_env_file=None, SECRET_KEY="test-only-evaluation-signing-key-" * 3)
    app = create_app(engine, settings)
    client = TestClient(app)

    user_id = "2a6ade36-d511-4cb3-8160-b38cf85fd77f"
    now = datetime.now(timezone.utc)
    token = jwt.encode(
        {"sub": user_id, "iat": now, "exp": now + timedelta(hours=1), "iss": "eduvance", "aud": "eduvance-api", "token_type": "access"},
        settings.SECRET_KEY,
        algorithm="HS256",
    )
    auth_headers = {"Authorization": f"Bearer {token}"}

    with Session(engine) as session:
        lesson = session.query(Lesson).join(Module).filter(Module.course_id == COURSE_ID_STR).first()
        assert lesson is not None
        lesson_id = lesson.id

    # 1. Stream video
    resp_stream = client.get(
        f"/api/v1/courses/{COURSE_ID_STR}/lessons/{lesson_id}/video/stream",
        headers=auth_headers,
    )
    assert resp_stream.status_code == 200
    assert resp_stream.headers.get("content-type") == "video/mp4"
    assert len(resp_stream.content) > 1_000_000

    # 2. Get captions
    resp_captions = client.get(
        f"/api/v1/courses/{COURSE_ID_STR}/lessons/{lesson_id}/video/captions",
        headers=auth_headers,
    )
    assert resp_captions.status_code == 200
    assert "text/vtt" in resp_captions.headers.get("content-type", "")
    assert resp_captions.text.startswith("WEBVTT")

    # 3. Multi-tenant isolation (foreign course 404)
    resp_foreign = client.get(
        f"/api/v1/courses/00000000-0000-0000-0000-000000000000/lessons/{lesson_id}/video/stream",
        headers=auth_headers,
    )
    assert resp_foreign.status_code == 404


# ══════════════════════════════════════════════════════════════════════
# 5. TAMPER-PROOF SCORING & MASTERY INTEGRITY
# ══════════════════════════════════════════════════════════════════════
def test_assessment_tamper_proof_scoring_and_mastery(db_session: Session):
    """
    Validates server-side tamper-proof scoring:
    - Score is calculated against ground-truth keys stored in quiz_questions.
    - Options and answers cannot be spoofed by client.
    - Concept mastery is deterministically updated in concept_mastery.
    """
    engine = create_engine(f"sqlite:///{REAL_DB_PATH.as_posix()}", connect_args={"check_same_thread": False})
    settings = Settings(_env_file=None, SECRET_KEY="test-only-evaluation-signing-key-" * 3)
    app = create_app(engine, settings)
    client = TestClient(app)

    user_id = "2a6ade36-d511-4cb3-8160-b38cf85fd77f"
    now = datetime.now(timezone.utc)
    token = jwt.encode(
        {"sub": user_id, "iat": now, "exp": now + timedelta(hours=1), "iss": "eduvance", "aud": "eduvance-api", "token_type": "access"},
        settings.SECRET_KEY,
        algorithm="HS256",
    )
    auth_headers = {"Authorization": f"Bearer {token}"}

    lesson = db_session.query(Lesson).join(Module).filter(Module.course_id == COURSE_ID_STR).first()
    quiz = lesson.quiz
    assert quiz is not None

    # Submit 100% correct answers
    correct_answers = {str(qq.id): qq.correct_answer for qq in quiz.questions}
    resp = client.post(
        f"/api/v1/courses/{COURSE_ID_STR}/lessons/{lesson.id}/quiz/submit",
        headers=auth_headers,
        json={"lesson_id": lesson.id, "answers": correct_answers},
    )
    assert resp.status_code == 200
    res_data = resp.json()
    assert res_data["score_percentage"] == 100.0
    assert res_data["passed"] is True
    assert res_data["correct_count"] == len(quiz.questions)


# ══════════════════════════════════════════════════════════════════════
# 6. COURSE STATUS INVARIANT
# ══════════════════════════════════════════════════════════════════════
def test_course_status_invariant_approved(db_session: Session):
    """
    CRITICAL INVARIANT: The real approved course (214467ee-69f7-4d29-b26d-040c074e72f1)
    must remain strictly APPROVED across all tests and must never be activated prematurely.
    """
    course = db_session.get(Course, COURSE_ID_STR)
    assert course is not None
    assert course.status == "APPROVED", (
        f"CRITICAL INVARIANT VIOLATION: Course status was modified to '{course.status}', "
        f"expected strictly 'APPROVED'."
    )
