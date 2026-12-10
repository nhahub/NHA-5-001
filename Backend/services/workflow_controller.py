"""
Eduvance AI - Central Workflow Controller & State Machine
WBS 4.1 - Course Lifecycle & Async Job Runner
WBS 4.3 - Video Generation Pipeline Integration
WBS 5.1 - Assessment Generation Pipeline Integration
WBS 5.4 - Project Generation Pipeline Integration

Orchestrates the asynchronous agent workflow:
UPLOADED -> EXTRACTING -> EXTRACTED -> DESIGNING_COURSE -> APPROVED
Tracks subtask lifecycles, manages bounded retry policies (max 2 retries), and saves real extraction, design, video, and assessment outputs. Downstream activation remains disabled until all components are ready.

Owner: Member 1 & Member 3
"""

from typing import Optional
from uuid import UUID

from sqlalchemy.orm import Session

from Backend.core.progress_schemas import WorkflowStatusResponse, WorkflowTaskResponse
from Database.models.all_models import (
    Course,
    WorkflowTask,
    _utcnow,
)


class WorkflowController:
    """
    Central workflow state machine and task tracking orchestrator.
    """

    MAX_RETRIES = 2

    def __init__(self, app_settings=None):
        from Backend.core.config import settings
        self.settings = app_settings or settings

    VALID_TRANSITIONS = {
        "DRAFT": ["EXTRACTING", "FAILED"],
        "UPLOADED": ["EXTRACTING", "FAILED"],
        "EXTRACTING": ["EXTRACTED", "FAILED"],
        "EXTRACTED": ["DESIGNING_COURSE", "FAILED"],
        "DESIGNING_COURSE": ["APPROVED", "FAILED"],
        "APPROVED": ["DESIGNING_COURSE"],
        "GENERATING_ASSETS": ["ACTIVE", "ASSETS_FAILED", "APPROVED", "FAILED"],
        "ASSETS_FAILED": ["GENERATING_ASSETS", "APPROVED", "FAILED"],
        "ACTIVE": ["ARCHIVED", "GENERATING_ASSETS"],
        "FAILED": ["DRAFT", "EXTRACTING", "DESIGNING_COURSE"],
    }

    def transition_course_status(
        self,
        session: Session,
        course_id: UUID,
        target_status: str,
    ) -> Course:
        """
        Validates and transitions course state machine according to architectural constraints.
        """
        str_course_id = str(course_id)
        course = session.query(Course).filter(Course.id == str_course_id).first()
        if not course:
            raise ValueError(f"Course with ID '{course_id}' not found.")

        if target_status in {"ACTIVE", "GENERATING_ASSETS"}:
            raise ValueError("Downstream components are not ready; activation is disabled")

        current = course.status
        allowed = self.VALID_TRANSITIONS.get(current, [])

        if target_status not in allowed and target_status != current:
            raise ValueError(
                f"Invalid course state transition from '{current}' to '{target_status}'. "
                f"Allowed target states: {allowed}"
            )

        course.status = target_status
        course.updated_at = _utcnow()
        session.commit()
        session.refresh(course)
        return course

    def create_task(
        self,
        session: Session,
        course_id: UUID,
        task_type: str,
    ) -> WorkflowTask:
        """Creates a new pending workflow task."""
        str_course_id = str(course_id)
        task = WorkflowTask(
            course_id=str_course_id,
            task_type=task_type.upper(),
            status="PENDING",
            retry_count=0,
            started_at=None,
            completed_at=None,
        )
        session.add(task)
        session.commit()
        session.refresh(task)
        return task

    def start_task(self, session: Session, task_id: str) -> WorkflowTask:
        """Marks a task as RUNNING and stamps started_at."""
        task = session.query(WorkflowTask).filter(WorkflowTask.id == task_id).first()
        if not task:
            raise ValueError(f"WorkflowTask '{task_id}' not found.")

        task.status = "RUNNING"
        task.started_at = _utcnow()
        session.commit()
        session.refresh(task)
        return task

    def complete_task(self, session: Session, task_id: str) -> WorkflowTask:
        """Marks a task as COMPLETED and stamps completed_at."""
        task = session.query(WorkflowTask).filter(WorkflowTask.id == task_id).first()
        if not task:
            raise ValueError(f"WorkflowTask '{task_id}' not found.")

        task.status = "COMPLETED"
        task.completed_at = _utcnow()
        session.commit()
        session.refresh(task)
        return task

    def fail_task(
        self,
        session: Session,
        task_id: str,
        error_log: str,
    ) -> WorkflowTask:
        """
        Handles task failure: increments retry_count and re-queues if within MAX_RETRIES.
        If retry budget is exhausted, sets status to FAILED and updates Course status.
        """
        task = session.query(WorkflowTask).filter(WorkflowTask.id == task_id).first()
        if not task:
            raise ValueError(f"WorkflowTask '{task_id}' not found.")

        task.retry_count += 1
        task.error_log = error_log

        if task.retry_count <= self.MAX_RETRIES:
            # Re-queue for retry
            task.status = "PENDING"
        else:
            task.status = "FAILED"
            task.completed_at = _utcnow()

            # Isolate downstream asset task failures from degrading an APPROVED course to FAILED
            is_asset_task = (task.task_type or "").upper().startswith(
                ("VIDEO_GENERATION", "ASSESSMENT_GENERATION")
            )
            course = session.query(Course).filter(Course.id == task.course_id).first()
            if course:
                if course.status == "GENERATING_ASSETS":
                    course.status = "ASSETS_FAILED"
                elif is_asset_task and course.status == "APPROVED":
                    # Keep course APPROVED so player/regeneration routes remain recoverable
                    pass
                else:
                    course.status = "FAILED"

        session.commit()
        session.refresh(task)
        return task

    def get_workflow_status(
        self,
        session: Session,
        course_id: UUID,
    ) -> WorkflowStatusResponse:
        """Summarizes real-time workflow execution progress and task list for a course."""
        str_course_id = str(course_id)
        course = session.query(Course).filter(Course.id == str_course_id).first()
        if not course:
            raise ValueError(f"Course with ID '{course_id}' not found.")

        tasks = (
            session.query(WorkflowTask)
            .filter(WorkflowTask.course_id == str_course_id)
            .order_by(WorkflowTask.started_at.asc())
            .all()
        )

        total = len(tasks)
        completed = sum(1 for t in tasks if t.status == "COMPLETED")
        failed = sum(1 for t in tasks if t.status == "FAILED")

        pct = round((completed / total) * 100.0, 1) if total > 0 else (100.0 if course.status == "ACTIVE" else 0.0)

        task_responses = [WorkflowTaskResponse.model_validate(t) for t in tasks]

        return WorkflowStatusResponse(
            course_id=str_course_id,
            course_status=course.status,
            total_tasks=total,
            completed_tasks=completed,
            failed_tasks=failed,
            progress_percentage=pct,
            tasks=task_responses,
        )

    def run_content(self, session, course_id, storage, checkpoint=None):
        """Execute real components with atomic saved output + task completion.

        Two automatic retries after the first attempt. Completed extraction is
        reused on a manual retry. Page diagnostics survive extraction failures;
        failed generated chunks, concepts and outlines are rolled back.
        """
        from AI_Modules.Extraction.pipeline import ContentExtractionPipeline, ExtractionReviewRequired
        from AI_Modules.Extraction.persistence import ExtractionPersistenceService
        from Backend.services.lesson_writer import run_lesson_batch
        from Database.models.all_models import Document, ProcessingJob
        extraction_store = ExtractionPersistenceService()
        for kind in ("EXTRACTION", "COURSE_DESIGN", "LESSON_WRITING"):
            if checkpoint:
                checkpoint(kind)
            done = session.query(WorkflowTask).filter_by(
                course_id=str(course_id), task_type=kind, status="COMPLETED").first()
            if done:
                continue
            task = self.create_task(session, course_id, kind)
            task_id = task.id
            for attempt in range(self.MAX_RETRIES + 1):
                self.start_task(session, task_id)
                try:
                    course = session.get(Course, str(course_id))
                    if kind == "EXTRACTION":
                        course.status = "EXTRACTING"
                    elif kind == "COURSE_DESIGN":
                        course.status = "DESIGNING_COURSE"
                    session.commit()
                    if kind == "EXTRACTION":
                        documents = session.query(Document).filter_by(course_id=str(course_id)).order_by(Document.created_at, Document.id).all()
                        if not documents or len(documents) > self.settings.MAX_DOCUMENTS_PER_COURSE or sum(d.page_count for d in documents) > self.settings.MAX_PAGES_TOTAL:
                            raise ValueError(f"Course requires 1-{self.settings.MAX_DOCUMENTS_PER_COURSE} PDFs with at most {self.settings.MAX_PAGES_TOTAL} total pages")
                        sources = []
                        for document in documents:
                            path = storage.get_document_path(str(course_id), document.file_path)
                            if path is None:
                                raise ValueError("Source PDF is missing; restore it before retrying")
                            sources.append((UUID(document.id), path))
                        from AI_Modules.Extraction.pdf_validator import PDFValidator
                        result = ContentExtractionPipeline(validator=PDFValidator(max_pages=self.settings.MAX_PAGES_TOTAL)).process_course_documents(
                            UUID(str(course_id)), sources, persist=False,
                            page_progress=lambda doc_id, page: extraction_store.save_document_pages(
                                session, course_id, doc_id, [page], commit=True),
                            page_observer=lambda doc_id, pages: extraction_store.save_document_pages(
                                session, course_id, doc_id, pages, commit=True))
                        extraction_store.save_extraction_output(session, result, commit=False)
                    elif kind == "COURSE_DESIGN":
                        extracted = extraction_store.load_extraction_output(session, UUID(str(course_id)))
                        if extracted is None:
                            raise ValueError("Saved extraction is missing")
                        from Backend.services.course_graph import run_course_graph
                        run_course_graph(
                            session,
                            course_id,
                            task_id,
                            extracted,
                            checkpoint=checkpoint,
                            finalize_course_ready=False,
                        )
                    else:
                        from sqlalchemy import select
                        from Database.models.all_models import Lesson, LessonVersion, Module

                        lesson_job = ProcessingJob(
                            course_id=str(course_id),
                            user_id=course.user_id,
                            job_type="LESSON_WRITING",
                            status="RUNNING",
                            current_stage="LESSON_WRITING",
                        )
                        session.add(lesson_job)
                        session.commit()
                        try:
                            run_lesson_batch(
                                session,
                                lesson_job,
                                checkpoint or (lambda stage: None),
                                batch_limit=None,
                            )
                            course_lessons = set(
                                session.scalars(
                                    select(Lesson.id).join(Module).where(Module.course_id == str(course_id))
                                )
                            )
                            written_lessons = set(
                                session.scalars(
                                    select(LessonVersion.lesson_id)
                                    .join(Lesson)
                                    .join(Module)
                                    .where(Module.course_id == str(course_id))
                                )
                            )
                            if not course_lessons or not course_lessons <= written_lessons:
                                raise ValueError("Course readiness requires generated content for all lessons")
                            lesson_job = session.get(ProcessingJob, lesson_job.id)
                            if lesson_job is not None:
                                lesson_job.status = "COMPLETED"
                                lesson_job.completed_at = _utcnow()
                                lesson_job.error_message = None
                            course = session.get(Course, str(course_id))
                            if course is not None:
                                course.status = "APPROVED"
                            session.commit()
                        except Exception:
                            lesson_job_row = session.get(ProcessingJob, lesson_job.id)
                            if lesson_job_row is not None:
                                lesson_job_row.status = "FAILED"
                                lesson_job_row.completed_at = _utcnow()
                                session.commit()
                            raise
                    task = session.get(WorkflowTask, task_id)
                    task.status = "COMPLETED"
                    task.completed_at = _utcnow()
                    task.error_log = None
                    session.commit()
                    break
                except ExtractionReviewRequired as exc:
                    session.rollback()
                    task = session.get(WorkflowTask, task_id)
                    task.status, task.completed_at, task.error_log = "FAILED", _utcnow(), str(exc)
                    session.get(Course, str(course_id)).status = "FAILED"
                    session.commit()
                    return
                except Exception as exc:
                    from Backend.services.job_coordinator import JobCancelled
                    if isinstance(exc, JobCancelled):
                        raise
                    session.rollback()
                    task = self.fail_task(session, task_id, f"{kind} failed on attempt {attempt + 1}. Check source content and retry.")
                    if task.status == "FAILED":
                        return

    def run_video_generation(
        self,
        session: Session,
        course_id: UUID,
        storage=None,
        lesson_id: Optional[UUID] = None,
        prefer_offline_mock: bool = False,
        checkpoint=None,
        job_id: Optional[str] = None,
    ):
        """
        Executes per-lesson video generation for an approved course lesson using its reviewed
        LessonVersion content, linking version-aware state via AssetVersionLink.
        Does NOT mark the course ACTIVE; course remains APPROVED.
        """
        import asyncio
        from pathlib import Path
        from Database.models.all_models import Course, Module, Lesson, VideoAsset, ProcessingJob
        from AI_Modules.Extraction.persistence import ExtractionPersistenceService
        from AI_Modules.Video_Pipeline.pipeline import VideoGenerationPipeline
        from AI_Modules.Video_Pipeline.audio_synthesizer import AudioSynthesizer
        from Backend.lesson_content import readable_version
        from Backend.services.storage_service import StorageService
        from Backend.services.video_version_service import (
            current_lesson_source_version,
            latest_video_link,
            upsert_video_asset_link,
        )
        from Backend.core.config import settings

        if lesson_id is None:
            raise ValueError("lesson_id is required; batch course-wide video generation is disabled.")

        course = session.get(Course, str(course_id))
        if not course:
            raise ValueError(f"Course with ID '{course_id}' not found.")
        if course.status not in {"APPROVED", "GENERATING_ASSETS"}:
            raise ValueError("Course must be in APPROVED status before generating video assets.")

        lesson = (
            session.query(Lesson)
            .join(Module, Lesson.module_id == Module.id)
            .filter(Lesson.id == str(lesson_id), Module.course_id == str(course_id))
            .first()
        )
        if not lesson:
            raise ValueError(f"Lesson with ID '{lesson_id}' not found in course '{course_id}'.")

        ready_version = readable_version(session, lesson)
        if ready_version is None:
            raise ValueError("Reviewed lesson content is required before generating this lesson video.")

        target_task_type = f"VIDEO_GENERATION_{lesson_id}"
        target_source_version = current_lesson_source_version(session, str(course_id), ready_version)
        lesson_content_payload = {
            "version_id": ready_version.id,
            "version_number": ready_version.version_number,
            "title": ready_version.title,
            "objectives": list(ready_version.objectives_json or []),
            "sections": list(ready_version.structured_sections_json or []),
        }

        # Reuse completed video when generated from the exact same reviewed lesson & source version.
        existing = session.query(VideoAsset).filter_by(
            lesson_id=str(lesson.id), generation_status="COMPLETED"
        ).first()
        existing_link = latest_video_link(session, lesson.id)
        if (
            existing
            and existing.video_path
            and Path(existing.video_path).exists()
            and existing_link is not None
            and not existing_link.is_stale
            and existing_link.lesson_version_id == ready_version.id
            and (existing_link.source_version or 1) == target_source_version
        ):
            if job_id:
                existing_link.job_id = str(job_id)
                session.commit()
            return [existing]

        # Load extracted chunks & concepts for source provenance anchoring
        extraction_store = ExtractionPersistenceService()
        extracted = extraction_store.load_extraction_output(session, UUID(str(course_id)))
        if not extracted:
            raise ValueError("Saved extraction is missing for course; cannot ground video scripts.")

        chunk_map = {str(c.chunk_id): c for c in extracted.chunks}
        concept_map = {str(c.concept_id): c for c in extracted.concepts}
        target_storage = storage or StorageService(settings.STORAGE_DIR)
        active_job_id = job_id
        if active_job_id is None:
            running_job = (
                session.query(ProcessingJob)
                .filter_by(course_id=str(course_id), job_type="VIDEO_GEN", lesson_id=str(lesson.id), status="RUNNING")
                .first()
            )
            if running_job is not None:
                active_job_id = running_job.id

        task = self.create_task(session, course_id, target_task_type)
        task_id = task.id

        audio_synth = AudioSynthesizer(prefer_offline_mock=prefer_offline_mock)
        pipeline = VideoGenerationPipeline(audio_synthesizer=audio_synth)

        for attempt in range(self.MAX_RETRIES + 1):
            self.start_task(session, task_id)
            try:
                if checkpoint:
                    checkpoint(f"VIDEO:{lesson.id}")

                matched_chunks = [chunk_map[cid] for cid in (lesson.source_chunk_ids or []) if cid in chunk_map]
                if not matched_chunks:
                    matched_chunks = extracted.chunks[:3]

                matched_concepts = [concept_map[cid] for cid in (lesson.target_concept_ids or []) if cid in concept_map]
                if not matched_concepts:
                    matched_concepts = extracted.concepts[:2]

                lesson_dir = target_storage.get_lesson_dir(str(course_id), str(lesson.id))

                asyncio.run(
                    pipeline.process_lesson_video(
                        lesson_id=UUID(lesson.id),
                        lesson_title=ready_version.title or lesson.title,
                        learning_objectives=ready_version.objectives_json or lesson.learning_objectives or ["Understand core principles"],
                        concepts=matched_concepts,
                        chunks=matched_chunks,
                        output_dir=lesson_dir,
                        session=session,
                        persist=True,
                        num_slides=3,
                        lesson_content=lesson_content_payload,
                    )
                )

                asset = session.query(VideoAsset).filter_by(lesson_id=str(lesson.id)).first()
                upsert_video_asset_link(
                    session,
                    str(course_id),
                    lesson.id,
                    lesson_version_id=ready_version.id,
                    source_version=target_source_version,
                    video_asset_id=asset.id if asset else None,
                    job_id=active_job_id,
                    status="completed",
                    is_stale=False,
                    stale_reason=None,
                )

                task = session.get(WorkflowTask, task_id)
                task.status = "COMPLETED"
                task.completed_at = _utcnow()
                task.error_log = None
                session.commit()
                return [asset] if asset else []
            except Exception as exc:
                from Backend.services.job_coordinator import JobCancelled
                if isinstance(exc, JobCancelled):
                    raise
                session.rollback()
                task = self.fail_task(session, task_id, f"{target_task_type} failed on attempt {attempt + 1}: {exc}")
                if task.status == "FAILED":
                    upsert_video_asset_link(
                        session,
                        str(course_id),
                        lesson.id,
                        lesson_version_id=ready_version.id,
                        source_version=target_source_version,
                        job_id=active_job_id,
                        status="failed",
                        is_stale=bool(existing and existing.generation_status == "COMPLETED"),
                        stale_reason=f"Video generation failed: {exc}" if existing else None,
                    )
                    session.commit()
                    raise RuntimeError(f"Video generation failed after {self.MAX_RETRIES + 1} attempts: {exc}") from exc

        return []

    def run_assessment_generation(
        self,
        session: Session,
        course_id: UUID,
        lesson_id: Optional[UUID] = None,
        num_questions: Optional[int] = None,
        passing_score: Optional[int] = None,
        assessment_pipeline: Optional[object] = None,
    ):
        """
        Executes automated assessment generation for all lessons in a course, or a specific lesson.
        Grounds questions in extracted concepts and source chunks (Contract 5).
        Tracks execution status in workflow_tasks with automatic retries (max 2 retries).
        Persists quiz, question, and practical exercise assets against each lesson.
        Does NOT mark the course ACTIVE; course remains APPROVED.
        """
        from Database.models.all_models import Course, Module, Lesson
        from AI_Modules.Extraction.persistence import ExtractionPersistenceService
        from Backend.services.assessment_graph import AssessmentGraph

        course = session.get(Course, str(course_id))
        if not course:
            raise ValueError(f"Course with ID '{course_id}' not found.")
        if course.status not in {"APPROVED", "GENERATING_ASSETS"}:
            raise ValueError("Course must be in APPROVED status before generating assessments.")

        target_task_type = f"ASSESSMENT_GENERATION_{lesson_id}" if lesson_id else "ASSESSMENT_GENERATION"

        # Load extracted chunks & concepts
        extraction_store = ExtractionPersistenceService()
        extracted = extraction_store.load_extraction_output(session, UUID(str(course_id)))
        if not extracted:
            raise ValueError("Saved extraction is missing for course; cannot ground assessments.")

        chunk_map = {str(c.chunk_id): c for c in extracted.chunks}
        concept_map = {str(c.concept_id): c for c in extracted.concepts}

        # Resolve target lessons
        if lesson_id:
            lesson = (
                session.query(Lesson)
                .join(Module, Lesson.module_id == Module.id)
                .filter(Lesson.id == str(lesson_id), Module.course_id == str(course_id))
                .first()
            )
            if not lesson:
                raise ValueError(f"Lesson with ID '{lesson_id}' not found in course '{course_id}'.")
            lessons = [lesson]
        else:
            lessons = (
                session.query(Lesson)
                .join(Module, Lesson.module_id == Module.id)
                .filter(Module.course_id == str(course_id))
                .order_by(Module.sequence_order, Lesson.sequence_order)
                .all()
            )
            if not lessons:
                raise ValueError("Course contains no lessons to generate assessments for.")

        task = self.create_task(session, course_id, target_task_type)
        task_id = task.id

        for attempt in range(self.MAX_RETRIES + 1):
            self.start_task(session, task_id)
            generated_packages = []
            try:
                for lesson in lessons:
                    matched_chunks = [chunk_map[cid] for cid in (lesson.source_chunk_ids or []) if cid in chunk_map]
                    if not matched_chunks:
                        matched_chunks = extracted.chunks[:3]

                    matched_concepts = [concept_map[cid] for cid in (lesson.target_concept_ids or []) if cid in concept_map]
                    if not matched_concepts:
                        matched_concepts = extracted.concepts[:2]
                        if matched_concepts:
                            lesson.target_concept_ids = [str(c.concept_id) for c in matched_concepts]
                            session.add(lesson)
                            session.flush()

                    pkg = AssessmentGraph(
                        session,
                        course,
                        lesson,
                        concepts=matched_concepts,
                        chunks=matched_chunks,
                        num_questions=num_questions,
                        passing_score=passing_score,
                        assessment_pipeline=assessment_pipeline,
                    ).run()
                    generated_packages.append(pkg)

                task = session.get(WorkflowTask, task_id)
                task.status = "COMPLETED"
                task.completed_at = _utcnow()
                task.error_log = None
                session.commit()
                return generated_packages
            except Exception as exc:
                session.rollback()
                task = self.fail_task(session, task_id, f"{target_task_type} failed on attempt {attempt + 1}: {exc}")
                if task.status == "FAILED":
                    raise RuntimeError(f"Assessment generation failed after {self.MAX_RETRIES + 1} attempts: {exc}") from exc

        return []
