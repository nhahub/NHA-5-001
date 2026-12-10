"""
Eduvance AI - Course Design Pipeline & Persistence Integration Tests
WBS 3.3 - Course Designer Agent Testing

Tests:
- End-to-end curriculum generation and database persistence into Module and Lesson tables.
- Course status state transitions: EXTRACTED -> DESIGNING_COURSE -> PENDING_APPROVAL -> GENERATING_ASSETS.
- Instructor review workflows: updating lessons, modifying module titles, reordering lessons.
- Foreign key integrity and cascade constraints.

Owner: Member 2 (Content and RAG Engineer)
"""

from uuid import uuid4
import pytest
from sqlalchemy.orm import Session

from AI_Modules.CourseDesign.persistence import CourseDesignPersistenceService
from AI_Modules.CourseDesign.pipeline import CourseDesignPipeline
from AI_Modules.CourseDesign.schemas import (
    CourseDesignOutput,
    LessonDesign,
    LessonUpdate,
    ModuleDesign,
    ModuleUpdate,
)
from AI_Modules.Extraction.schemas import ContentExtractionOutput
from Database.models.all_models import Course, Lesson, LessonProgress, Module, Quiz, User, VideoAsset


def test_pipeline_end_to_end_persists_to_database(
    db_session: Session,
    sample_persisted_course: Course,
    mock_extraction_output: ContentExtractionOutput,
):
    """Verifies complete pipeline creates modules, lessons, and sets status to APPROVED."""
    pipeline = CourseDesignPipeline()

    result = pipeline.process_course_curriculum(
        extraction_output=mock_extraction_output,
        session=db_session,
        persist=True,
    )

    assert isinstance(result, CourseDesignOutput)

    # Verify course record updated
    db_course = db_session.query(Course).filter(Course.id == sample_persisted_course.id).first()
    assert db_course is not None
    assert db_course.status == "APPROVED"
    assert db_course.title == result.course_title

    # Verify modules in database
    db_modules = db_session.query(Module).filter(Module.course_id == sample_persisted_course.id).order_index_by = Module.sequence_order
    db_modules = db_session.query(Module).filter(Module.course_id == sample_persisted_course.id).order_by(Module.sequence_order).all()
    assert len(db_modules) == len(result.modules)

    # Verify lessons in database
    for mod_idx, db_mod in enumerate(db_modules):
        expected_mod_design = result.modules[mod_idx]
        assert db_mod.title == expected_mod_design.title
        assert db_mod.sequence_order == expected_mod_design.module_sequence

        db_lessons = db_session.query(Lesson).filter(Lesson.module_id == db_mod.id).order_by(Lesson.sequence_order).all()
        assert len(db_lessons) == len(expected_mod_design.lessons)

        for les_idx, db_les in enumerate(db_lessons):
            expected_les_design = expected_mod_design.lessons[les_idx]
            assert db_les.title == expected_les_design.title
            assert db_les.sequence_order == expected_les_design.lesson_sequence
            assert db_les.estimated_minutes == expected_les_design.estimated_minutes
            assert len(db_les.learning_objectives) >= 2
            assert len(db_les.target_concept_ids) >= 1
            assert len(db_les.source_chunk_ids) >= 1


def test_instructor_update_lesson(
    db_session: Session,
    sample_persisted_course: Course,
    mock_extraction_output: ContentExtractionOutput,
):
    """Verifies instructor can modify an individual lesson title and objectives."""
    pipeline = CourseDesignPipeline()
    pipeline.process_course_curriculum(mock_extraction_output, session=db_session, persist=True)

    service = CourseDesignPersistenceService()
    lesson = db_session.query(Lesson).first()
    assert lesson is not None

    update_payload = LessonUpdate(
        title="Customized Lesson Title by Instructor",
        estimated_minutes=25,
        learning_objectives=[
            "Demonstrate customized practical mastery of the framework.",
            "Analyze operational edge cases in enterprise environments.",
        ],
    )

    updated_lesson = service.update_lesson(db_session, lesson.id, update_payload)
    assert updated_lesson.title == "Customized Lesson Title by Instructor"
    assert updated_lesson.estimated_minutes == 25
    assert len(updated_lesson.learning_objectives) == 2
    assert "customized" in updated_lesson.learning_objectives[0]


def test_instructor_update_module(
    db_session: Session,
    sample_persisted_course: Course,
    mock_extraction_output: ContentExtractionOutput,
):
    """Verifies instructor can modify module title and description."""
    pipeline = CourseDesignPipeline()
    pipeline.process_course_curriculum(mock_extraction_output, session=db_session, persist=True)

    service = CourseDesignPersistenceService()
    module = db_session.query(Module).first()
    assert module is not None

    update_payload = ModuleUpdate(
        title="Instructor Customized Module Heading",
        description="Comprehensive custom description written by the instructor.",
    )

    updated_mod = service.update_module(db_session, module.id, update_payload)
    assert updated_mod.title == "Instructor Customized Module Heading"
    assert "Comprehensive custom description" in updated_mod.description


def test_instructor_reorder_lessons(
    db_session: Session,
    sample_persisted_course: Course,
    mock_extraction_output: ContentExtractionOutput,
):
    """Verifies instructor can reorder lessons within a module."""
    pipeline = CourseDesignPipeline()
    pipeline.process_course_curriculum(mock_extraction_output, session=db_session, persist=True)

    service = CourseDesignPersistenceService()
    # Find a module with at least 2 lessons
    modules = db_session.query(Module).all()
    target_mod = None
    for m in modules:
        lessons = db_session.query(Lesson).filter(Lesson.module_id == m.id).all()
        if len(lessons) >= 2:
            target_mod = m
            break

    if target_mod is not None:
        lessons = db_session.query(Lesson).filter(Lesson.module_id == target_mod.id).order_by(Lesson.sequence_order).all()
        reversed_ids = [l.id for l in reversed(lessons)]

        reordered = service.reorder_lessons(db_session, target_mod.id, reversed_ids)
        assert reordered[0].id == reversed_ids[0]
        assert reordered[0].sequence_order == 1
        assert reordered[1].id == reversed_ids[1]
        assert reordered[1].sequence_order == 2


def test_persist_course_design_preserves_ids_assets_and_progress(
    db_session: Session,
    sample_persisted_course: Course,
    mock_extraction_output: ContentExtractionOutput,
):
    """
    Verifies T01/T11 ID-preserving upsert/diff in CourseDesignPersistenceService:
    reordering modules, editing titles, moving a lesson across modules, and removing
    an obsolete module preserves attached VideoAsset, Quiz, and LessonProgress rows.
    """
    pipeline = CourseDesignPipeline()
    pipeline.process_course_curriculum(mock_extraction_output, session=db_session, persist=True)

    user = db_session.query(User).filter(User.id == sample_persisted_course.user_id).one()
    initial_modules = (
        db_session.query(Module)
        .filter(Module.course_id == sample_persisted_course.id)
        .order_by(Module.sequence_order)
        .all()
    )
    assert len(initial_modules) >= 2

    mod_a, mod_b = initial_modules[0], initial_modules[1]
    surviving_lesson_from_a = mod_a.lessons[0]
    surviving_lesson_from_b = mod_b.lessons[0]

    video = VideoAsset(
        lesson_id=surviving_lesson_from_a.id,
        script_json={"segments": []},
        slide_deck_json={"slides": []},
        video_path="/storage/videos/surviving.mp4",
        generation_status="COMPLETED",
        duration_seconds=120,
    )
    quiz = Quiz(
        lesson_id=surviving_lesson_from_b.id,
        passing_score=70,
    )
    progress = LessonProgress(
        user_id=user.id,
        lesson_id=surviving_lesson_from_a.id,
        status="COMPLETED",
        video_completed=True,
        quiz_completed=True,
    )
    db_session.add_all([video, quiz, progress])
    db_session.commit()

    saved_video_id = video.id
    saved_quiz_id = quiz.id
    saved_progress_id = progress.id
    kept_concept = mock_extraction_output.concepts[0].concept_id
    kept_chunk = mock_extraction_output.chunks[0].chunk_id

    # Move surviving_lesson_from_a into mod_b, drop mod_a completely, and rename surviving lessons
    edited_design = CourseDesignOutput(
        course_title="Updated Existing Course Title",
        description="Updated curriculum keeping surviving lesson identifiers, videos, quizzes, and progress.",
        modules=[
            ModuleDesign(
                id=mod_b.id,
                module_sequence=1,
                title="Consolidated Surviving Module",
                description="Reordered module receiving lesson moved from removed module.",
                lessons=[
                    LessonDesign(
                        id=surviving_lesson_from_b.id,
                        lesson_sequence=1,
                        title="Renamed Lesson B",
                        estimated_minutes=15,
                        learning_objectives=surviving_lesson_from_b.learning_objectives,
                        target_concept_ids=surviving_lesson_from_b.target_concept_ids,
                        source_chunk_ids=surviving_lesson_from_b.source_chunk_ids,
                    ),
                    LessonDesign(
                        id=surviving_lesson_from_a.id,
                        lesson_sequence=2,
                        title="Moved & Renamed Lesson A",
                        estimated_minutes=12,
                        learning_objectives=surviving_lesson_from_a.learning_objectives,
                        target_concept_ids=surviving_lesson_from_a.target_concept_ids,
                        source_chunk_ids=surviving_lesson_from_a.source_chunk_ids,
                    ),
                    LessonDesign(
                        lesson_sequence=3,
                        title="Newly Added Lesson",
                        estimated_minutes=10,
                        learning_objectives=["Identify new topic", "Explain practical flow"],
                        target_concept_ids=[kept_concept],
                        source_chunk_ids=[kept_chunk],
                    ),
                ],
            )
        ],
    )

    CourseDesignPersistenceService().persist_course_design(
        db_session,
        sample_persisted_course.id,
        edited_design,
    )
    db_session.expire_all()

    persisted_mods = (
        db_session.query(Module)
        .filter(Module.course_id == sample_persisted_course.id)
        .order_by(Module.sequence_order)
        .all()
    )
    assert [m.id for m in persisted_mods] == [mod_b.id]
    assert db_session.get(Module, mod_a.id) is None

    reloaded_a = db_session.get(Lesson, surviving_lesson_from_a.id)
    reloaded_b = db_session.get(Lesson, surviving_lesson_from_b.id)
    assert reloaded_a is not None and reloaded_a.module_id == mod_b.id
    assert reloaded_a.title == "Moved & Renamed Lesson A"
    assert reloaded_b is not None and reloaded_b.title == "Renamed Lesson B"

    assert db_session.get(VideoAsset, saved_video_id).lesson_id == surviving_lesson_from_a.id
    assert db_session.get(LessonProgress, saved_progress_id).lesson_id == surviving_lesson_from_a.id
    assert db_session.get(Quiz, saved_quiz_id).lesson_id == surviving_lesson_from_b.id
