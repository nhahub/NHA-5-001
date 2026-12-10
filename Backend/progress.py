"""
Eduvance AI - Progress & Workflow REST API Router
WBS 4.1 workflow lifecycle, WBS 4.3 video generation, WBS 5.1 assessment generation, WBS 5.2 assessment scoring & storage, and WBS 5.3 progress endpoints

Provides authenticated REST endpoints for:
- Querying Contract 6 ProgressEvaluationOutput (overall completion, concept mastery, recommendations)
- Inspecting real-time WorkflowStatusResponse (asynchronous job tracking)
- Approving validated course outlines without prematurely activating unready assets
- Generating lesson video assets for approved courses through the workflow controller
- Inspecting and streaming generated video and caption assets per lesson
- Generating and retrieving grounded quizzes, answer keys, and practical exercise rubrics per lesson
- Submitting quizzes with strict server-side scoring and concept mastery updates (WBS 5.2)
- Submitting practical exercises and querying concept mastery breakdowns (WBS 5.2)

Owner: Member 1, Member 3 & Member 4
"""

from pathlib import Path
from typing import List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Header
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from AI_Modules.Assessment.persistence import AssessmentPersistenceService
from AI_Modules.Assessment.schemas import (
    AssessmentPackageOutput,
    PracticalExerciseEvaluationResult,
    PracticalExerciseSpec,
    PracticalExerciseSubmission,
    PublicAssessmentPackageOutput,
    PublicQuizSpec,
    QuizResult,
    QuizSubmission,
)
from Backend.auth import AuthDependencies
from Backend.core.config import Settings
from Backend.courses import CourseResponse, owned_course, owned_lesson
from Backend.core.progress_schemas import (
    ConceptMasteryItem,
    LessonProgressResponse,
    ProgressEvaluationOutput,
    RecommendationItem,
    VideoAssetResponse,
    WorkflowStatusResponse,
)
from Backend.services.event_service import EventService
from Backend.services.llm_gateway import LLMGateway
from Backend.services.progress_engine import ProgressEngine
from Backend.services.storage_service import StorageService
from Backend.services.workflow_controller import WorkflowController
from Database.models.all_models import (
    Concept,
    ConceptMastery,
    Course,
    Lesson,
    LessonProgress,
    Module,
    User,
    VideoAsset,
)


def progress_router(
    dependencies: AuthDependencies,
    storage: StorageService | None = None,
    app_settings: Settings | None = None,
    llm_gateway: LLMGateway | None = None,
) -> APIRouter:
    router = APIRouter(prefix="/courses", tags=["Progress & Workflow"])
    progress_engine = ProgressEngine()
    workflow_controller = WorkflowController()
    assessment_store = AssessmentPersistenceService()
    gateway = llm_gateway or LLMGateway(settings=app_settings)
    event_service = EventService(llm_gateway=gateway)
    storage_svc = storage or StorageService()

    @router.get("/{course_id}/progress", response_model=ProgressEvaluationOutput)
    def get_course_progress(
        course_id: UUID,
        current_user: User = Depends(dependencies.current_user),
        session: Session = Depends(dependencies.database),
    ):
        """
        Evaluates a learner's progression across the course and its concepts (Contract 6).
        """
        owned_course(session, course_id, current_user.id)

        try:
            progress_output = progress_engine.evaluate_course_progress(
                session=session,
                user_id=UUID(current_user.id),
                course_id=course_id,
            )
            return progress_output
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e))

    @router.get("/{course_id}/mastery", response_model=List[ConceptMasteryItem])
    def get_course_concept_mastery(
        course_id: UUID,
        current_user: User = Depends(dependencies.current_user),
        session: Session = Depends(dependencies.database),
    ):
        """
        Retrieves concept-level mastery scores and revision flags for all course concepts.
        """
        owned_course(session, course_id, current_user.id)
        return event_service.get_course_mastery(session, UUID(current_user.id), course_id)

    @router.get("/{course_id}/recommendations", response_model=List[RecommendationItem])
    def get_course_recommendations(
        course_id: UUID,
        current_user: User = Depends(dependencies.current_user),
        session: Session = Depends(dependencies.database),
    ):
        """
        Retrieves deterministic, prerequisite-aware remedial revision recommendations (Contract 6).
        """
        owned_course(session, course_id, current_user.id)
        try:
            return progress_engine.get_recommendations(
                session=session,
                user_id=UUID(current_user.id),
                course_id=course_id,
            )
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e))

    @router.get("/{course_id}/lessons-progress", response_model=List[LessonProgressResponse])
    def get_course_lessons_progress(
        course_id: UUID,
        current_user: User = Depends(dependencies.current_user),
        session: Session = Depends(dependencies.database),
    ):
        """
        Retrieves progress statuses across all lessons in the course for the authenticated learner.
        """
        owned_course(session, course_id, current_user.id)
        try:
            return progress_engine.get_course_lessons_progress(
                session=session,
                user_id=UUID(current_user.id),
                course_id=course_id,
            )
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e))

    @router.get("/{course_id}/lessons/{lesson_id}/progress", response_model=LessonProgressResponse)
    def get_lesson_progress(
        course_id: UUID,
        lesson_id: UUID,
        current_user: User = Depends(dependencies.current_user),
        session: Session = Depends(dependencies.database),
    ):
        """
        Retrieves progress status for a specific lesson for the authenticated learner.
        """
        owned_lesson(session, course_id, lesson_id, current_user.id)

        progress = progress_engine.get_lesson_progress(
            session=session,
            user_id=UUID(current_user.id),
            lesson_id=lesson_id,
        )
        if not progress:
            raise HTTPException(status_code=404, detail="Lesson progress not found.")
        return progress

    @router.get("/{course_id}/workflow", response_model=WorkflowStatusResponse)
    def get_course_workflow(
        course_id: UUID,
        current_user: User = Depends(dependencies.current_user),
        session: Session = Depends(dependencies.database),
    ):
        """
        Retrieves real-time progress and task statuses across background pipeline jobs.
        """
        owned_course(session, course_id, current_user.id)

        try:
            status = workflow_controller.get_workflow_status(session, course_id)
            return status
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e))

    @router.post("/{course_id}/generate-videos", status_code=202)
    @router.post("/{course_id}/generate-video", status_code=202)
    def generate_course_videos(
        course_id: UUID,
        request: Request,
        idempotency_key: str | None = Header(default=None, max_length=128),
        lesson_id: Optional[UUID] = Query(default=None),
        current_user: User = Depends(dependencies.current_user),
        session: Session = Depends(dependencies.database),
    ):
        """
        Generates narrated video presentations, synchronized WebVTT captions,
        and database VideoAsset records for an approved course.
        """
        owned_course(session, course_id, current_user.id)
        if lesson_id is None:
            raise HTTPException(
                status_code=400,
                detail="lesson_id is required; batch course-wide video generation is disabled.",
            )
        lesson = owned_lesson(session, course_id, lesson_id, current_user.id)
        course = session.get(Course, str(course_id))
        if not course:
            raise HTTPException(status_code=404, detail="Course not found.")

        if course.status != "APPROVED":
            raise HTTPException(
                status_code=400,
                detail=f"Course must be in APPROVED status before generating video assets (current: {course.status}).",
            )

        from Backend.lesson_content import readable_version
        if readable_version(session, lesson) is None:
            raise HTTPException(
                status_code=409,
                detail="Reviewed lesson content is required before generating this lesson video.",
            )

        try:
            from Backend.services.job_coordinator import enqueue
            from Backend.jobs import job_response
            if not request.app.state.jobs.available():
                raise HTTPException(503, "Jobs require a migrated, file-backed SQLite database")
            job = enqueue(session, course_id, current_user.id, "VIDEO_GEN",
                          str(lesson_id), key=idempotency_key)
            result = job_response(job)
            request.app.state.jobs.start()
            return result
        except ValueError as e:
            raise HTTPException(status_code=409, detail=str(e))

    @router.get("/{course_id}/lessons/{lesson_id}/video", response_model=VideoAssetResponse)
    def get_lesson_video(
        course_id: UUID,
        lesson_id: UUID,
        current_user: User = Depends(dependencies.current_user),
        session: Session = Depends(dependencies.database),
    ):
        """
        Retrieves the generated VideoAsset record for a specific lesson.
        """
        lesson = owned_lesson(session, course_id, lesson_id, current_user.id)

        asset = session.query(VideoAsset).filter(VideoAsset.lesson_id == str(lesson_id)).first()
        if not asset:
            raise HTTPException(status_code=404, detail="Video asset not found for this lesson.")
        from Backend.services.video_version_service import get_lesson_video_status
        version_state = get_lesson_video_status(session, course_id, lesson)
        return VideoAssetResponse.from_asset(asset, course_id=course_id, version_state=version_state)

    @router.get("/{course_id}/lessons/{lesson_id}/video/stream")
    def stream_lesson_video(
        course_id: UUID,
        lesson_id: UUID,
        current_user: User = Depends(dependencies.current_user),
        session: Session = Depends(dependencies.database),
    ):
        """
        Streams the compiled MP4 video file for a specific lesson with range support.
        """
        owned_lesson(session, course_id, lesson_id, current_user.id)

        asset = session.query(VideoAsset).filter(VideoAsset.lesson_id == str(lesson_id)).first()
        if not asset or not asset.video_path or not Path(asset.video_path).exists():
            raise HTTPException(status_code=404, detail="Video file not found for this lesson.")

        return FileResponse(
            path=asset.video_path,
            media_type="video/mp4",
            filename=f"lesson_{lesson_id}.mp4",
            headers={"Accept-Ranges": "bytes", "Cache-Control": "private, no-store"},
        )

    @router.get("/{course_id}/lessons/{lesson_id}/video/captions")
    def get_lesson_captions(
        course_id: UUID,
        lesson_id: UUID,
        current_user: User = Depends(dependencies.current_user),
        session: Session = Depends(dependencies.database),
    ):
        """
        Returns synchronized WebVTT captions for browser HTML5 <track> video player.
        """
        owned_lesson(session, course_id, lesson_id, current_user.id)

        asset = session.query(VideoAsset).filter(VideoAsset.lesson_id == str(lesson_id)).first()
        if not asset:
            raise HTTPException(status_code=404, detail="Video asset not found for this lesson.")

        # Decouple caption path discovery from asset.video_path so captions still resolve
        # independently of compiled MP4 location or availability.
        vtt_candidates = []
        if asset.srt_subtitles_path:
            srt_path = Path(asset.srt_subtitles_path)
            vtt_candidates.extend([srt_path.with_suffix(".vtt"), srt_path.parent / "captions.vtt"])
        vtt_candidates.append(storage_svc.get_lesson_dir(str(course_id), str(lesson_id)) / "captions.vtt")
        if asset.video_path:
            vtt_candidates.append(Path(asset.video_path).parent / "captions.vtt")

        for vtt_file in vtt_candidates:
            if vtt_file.exists():
                return FileResponse(
                    path=str(vtt_file),
                    media_type="text/vtt",
                    filename=f"captions_{lesson_id}.vtt",
                    headers={"Cache-Control": "private, no-store"},
                )

        if asset.srt_subtitles_path and Path(asset.srt_subtitles_path).exists():
            return FileResponse(
                path=asset.srt_subtitles_path,
                media_type="text/plain",
                filename=f"captions_{lesson_id}.srt",
                headers={"Cache-Control": "private, no-store"},
            )

        raise HTTPException(status_code=404, detail="Subtitles not found for this lesson.")

    @router.post("/{course_id}/generate-assessments", response_model=List[AssessmentPackageOutput])
    def generate_course_assessments(
        course_id: UUID,
        lesson_id: Optional[UUID] = Query(default=None),
        num_questions: Optional[int] = Query(default=None, ge=4, le=8),
        passing_score: Optional[int] = Query(default=None, ge=1, le=100),
        current_user: User = Depends(dependencies.current_user),
        session: Session = Depends(dependencies.database),
    ):
        """
        Generates grounded quizzes and practical exercise rubrics for an approved course.
        Supports single-lesson or course-wide generation. Course remains APPROVED.
        """
        owned_course(session, course_id, current_user.id)
        if lesson_id is not None:
            owned_lesson(session, course_id, lesson_id, current_user.id)
        course = session.get(Course, str(course_id))
        if not course:
            raise HTTPException(status_code=404, detail="Course not found.")

        if course.status != "APPROVED":
            raise HTTPException(
                status_code=400,
                detail=f"Course must be in APPROVED status before generating assessments (current: {course.status}).",
            )

        try:
            packages = workflow_controller.run_assessment_generation(
                session=session,
                course_id=course_id,
                lesson_id=lesson_id,
                num_questions=num_questions,
                passing_score=passing_score,
            )
            return packages
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @router.get("/{course_id}/lessons/{lesson_id}/assessment", response_model=PublicAssessmentPackageOutput)
    def get_lesson_assessment(
        course_id: UUID,
        lesson_id: UUID,
        current_user: User = Depends(dependencies.current_user),
        session: Session = Depends(dependencies.database),
    ):
        """
        Retrieves the learner-facing assessment package (with pre-submission quiz answer keys omitted).
        """
        owned_lesson(session, course_id, lesson_id, current_user.id)
        pkg = assessment_store.load_assessment_package(session, lesson_id)
        if not pkg:
            raise HTTPException(status_code=404, detail="Assessment package not found for this lesson.")
        return PublicAssessmentPackageOutput.model_validate(pkg)

    @router.get("/{course_id}/lessons/{lesson_id}/quiz", response_model=PublicQuizSpec)
    def get_lesson_quiz(
        course_id: UUID,
        lesson_id: UUID,
        current_user: User = Depends(dependencies.current_user),
        session: Session = Depends(dependencies.database),
    ):
        """
        Retrieves the learner-facing QuizSpec for a lesson (omitting correct_answer and explanation).
        """
        owned_lesson(session, course_id, lesson_id, current_user.id)
        pkg = assessment_store.load_assessment_package(session, lesson_id)
        if not pkg or not pkg.quiz:
            raise HTTPException(status_code=404, detail="Quiz not found for this lesson.")
        return PublicQuizSpec.model_validate(pkg.quiz)

    @router.post("/{course_id}/lessons/{lesson_id}/quiz/submit", response_model=QuizResult)
    def submit_lesson_quiz(
        course_id: UUID,
        lesson_id: UUID,
        submission: QuizSubmission,
        current_user: User = Depends(dependencies.current_user),
        session: Session = Depends(dependencies.database),
    ):
        """
        Submits learner quiz answers, computes scores strictly server-side,
        updates concept mastery and lesson progress, and returns detailed QuizResult.
        """
        owned_lesson(session, course_id, lesson_id, current_user.id)
        if submission.lesson_id != lesson_id:
            raise HTTPException(status_code=400, detail="Mismatched lesson_id in payload and URL path.")

        try:
            result = event_service.submit_quiz(
                session=session,
                user_id=UUID(current_user.id),
                course_id=course_id,
                lesson_id=lesson_id,
                answers=submission.answers,
            )
            return result
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @router.get("/{course_id}/lessons/{lesson_id}/quiz/result", response_model=QuizResult)
    def get_latest_lesson_quiz_result(
        course_id: UUID,
        lesson_id: UUID,
        current_user: User = Depends(dependencies.current_user),
        session: Session = Depends(dependencies.database),
    ):
        """
        Retrieves the latest evaluated quiz attempt result for the authenticated learner.
        """
        owned_lesson(session, course_id, lesson_id, current_user.id)
        result = event_service.get_latest_quiz_result(session, UUID(current_user.id), lesson_id)
        if not result:
            raise HTTPException(status_code=404, detail="No quiz attempts found for this lesson.")
        return result

    @router.get("/{course_id}/lessons/{lesson_id}/exercise", response_model=PracticalExerciseSpec)
    def get_lesson_exercise(
        course_id: UUID,
        lesson_id: UUID,
        current_user: User = Depends(dependencies.current_user),
        session: Session = Depends(dependencies.database),
    ):
        """
        Retrieves the PracticalExerciseSpec for a lesson.
        """
        owned_lesson(session, course_id, lesson_id, current_user.id)
        pkg = assessment_store.load_assessment_package(session, lesson_id)
        if not pkg or not pkg.practical_exercise:
            raise HTTPException(status_code=404, detail="Practical exercise not found for this lesson.")
        return pkg.practical_exercise

    @router.post("/{course_id}/lessons/{lesson_id}/exercise/submit", response_model=PracticalExerciseEvaluationResult)
    def submit_lesson_exercise(
        course_id: UUID,
        lesson_id: UUID,
        submission: PracticalExerciseSubmission,
        current_user: User = Depends(dependencies.current_user),
        session: Session = Depends(dependencies.database),
    ):
        """
        Submits practical exercise solution, stores audit event, and returns rubric feedback.
        """
        owned_lesson(session, course_id, lesson_id, current_user.id)
        if submission.lesson_id != lesson_id:
            raise HTTPException(status_code=400, detail="Mismatched lesson_id in payload and URL path.")

        try:
            result = event_service.submit_exercise(
                session=session,
                user_id=UUID(current_user.id),
                course_id=course_id,
                lesson_id=lesson_id,
                submission=submission,
            )
            return result
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    return router
