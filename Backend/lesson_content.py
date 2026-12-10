"""Owner-only lesson drafting jobs and version inspection (not publication)."""
from uuid import UUID
from fastapi import APIRouter, Depends, Header, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session
from Backend.courses import owned_course
from Backend.services.job_coordinator import enqueue
from Backend.jobs import job_response
from Database.models.all_models import User, Lesson, Module, LessonVersion, ReviewResult, ProcessingJob, Document, ContentChunk


def readable_version(session, lesson):
    """Honor an active reviewed version, otherwise expose the latest reviewed draft."""
    rows = session.scalars(select(LessonVersion).where(LessonVersion.lesson_id == lesson.id,
        LessonVersion.status.in_(('REVIEWED','APPROVED')))
        .order_by(LessonVersion.is_active.desc(), LessonVersion.version_number.desc())).all()
    for row in rows:
        review = session.scalar(select(ReviewResult).where(ReviewResult.lesson_version_id == row.id,
            ReviewResult.lesson_id == lesson.id, ReviewResult.target_type == 'LESSON')
            .order_by(ReviewResult.created_at.desc()).limit(1))
        if review and review.passed and review.decision == 'APPROVED':
            return row
    return None


def content_status(session, course_id, lesson):
    ready = readable_version(session, lesson)
    latest = session.scalar(select(LessonVersion).where(LessonVersion.lesson_id == lesson.id)
        .order_by(LessonVersion.version_number.desc()).limit(1))
    jobs = session.scalars(select(ProcessingJob).where(ProcessingJob.course_id == str(course_id),
        ProcessingJob.job_type == 'LESSON_WRITING').order_by(ProcessingJob.created_at.desc())).all()
    job = next((j for j in jobs if j.lesson_id == lesson.id or (not j.lesson_id and
        (lesson.id in (j.payload_json or {}).get('lesson_ids', []) or (not j.payload_json and j.status == 'QUEUED')))), None)
    status = 'ready' if ready else ('generating' if job and job.status in ('QUEUED','RUNNING') else
        ('needs_review' if latest else ('failed' if job and job.status in ('FAILED','CANCELLED') else 'pending')))
    from Backend.services.video_version_service import get_lesson_video_status

    video_state = get_lesson_video_status(session, course_id, lesson)
    return ready, dict(lesson_id=lesson.id, title=lesson.title, status=status,
        version_number=ready.version_number if ready else None,
        latest_status=latest.status if latest else None,
        newer_draft=bool(ready and latest and latest.version_number > ready.version_number),
        job_status=job.status if job else None,
        video_status=video_state['status'],
        video_is_stale=video_state['is_stale'],
        video_lesson_version_id=video_state['lesson_version_id'])


def lesson_content_router(dependencies):
    router = APIRouter(prefix='/courses', tags=['Lesson drafts'])

    def owned_lesson(session, course_id, lesson_id, user):
        owned_course(session, course_id, user.id)
        lesson = session.scalar(select(Lesson).join(Module).where(Module.course_id == str(course_id), Lesson.id == str(lesson_id)))
        if lesson is None:
            raise HTTPException(404, 'Lesson not found')
        return lesson

    def readable_course(session, course_id, user):
        course = owned_course(session, course_id, user.id)
        if course.status not in ('APPROVED','ACTIVE','ASSETS_FAILED'):
            raise HTTPException(409, 'Complete course processing before reading lesson content')
        return course

    @router.get('/{course_id}/lesson-content')
    def availability(course_id: UUID, user: User = Depends(dependencies.current_user),
                     session: Session = Depends(dependencies.database)):
        readable_course(session, course_id, user)
        lessons = session.scalars(select(Lesson).join(Module).where(Module.course_id == str(course_id))
            .order_by(Module.sequence_order, Lesson.sequence_order)).all()
        items = [content_status(session, course_id, lesson)[1] for lesson in lessons]
        busy = bool(session.scalar(select(ProcessingJob.id).where(ProcessingJob.course_id == str(course_id),
            ProcessingJob.status.in_(('QUEUED','RUNNING'))).limit(1)))
        return dict(lessons=items, ready=sum(item['status']=='ready' for item in items), total=len(items), busy=busy)

    @router.get('/{course_id}/lessons/{lesson_id}/content')
    def content(course_id: UUID, lesson_id: UUID, user: User = Depends(dependencies.current_user),
                session: Session = Depends(dependencies.database)):
        readable_course(session, course_id, user)
        lesson = owned_lesson(session, course_id, lesson_id, user)
        version, result = content_status(session, course_id, lesson)
        if version is None:
            return result
        citations = []
        for ref in version.source_refs_json or []:
            document = session.scalar(select(Document).where(Document.id == ref.get('document_id'), Document.course_id == str(course_id)))
            chunk = session.scalar(select(ContentChunk).where(ContentChunk.id == ref.get('chunk_id'), ContentChunk.document_id == ref.get('document_id')))
            if document is None or chunk is None or ref.get('page_number') != chunk.page_number:
                raise HTTPException(409, 'Reviewed source references need repair before reading this lesson')
            citations.append({**ref, 'filename':document.filename, 'text':chunk.text_content})
        return {**result, 'version_id':version.id, 'title':version.title,
            'objectives':version.objectives_json, 'prerequisites':version.prerequisites_json,
            'estimated_minutes':version.estimated_minutes, 'sections':version.structured_sections_json,
            'source_refs':citations, 'review_status':version.status}

    @router.post('/{course_id}/generate-lessons', status_code=202)
    def generate(course_id: UUID, request: Request, lesson_id: UUID | None = None,
                 idempotency_key: str | None = Header(default=None, max_length=128),
                 user: User = Depends(dependencies.current_user), session: Session = Depends(dependencies.database)):
        owned_course(session, course_id, user.id)
        if lesson_id:
            owned_lesson(session, course_id, lesson_id, user)
        if not request.app.state.jobs.available():
            raise HTTPException(503, 'Lesson jobs require migrated file-backed SQLite')
        try:
            job = enqueue(session, course_id, user.id, 'LESSON_WRITING', str(lesson_id) if lesson_id else None, key=idempotency_key)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from None
        result = job_response(job)
        request.app.state.jobs.start()
        return result

    @router.get('/{course_id}/lessons/{lesson_id}/versions')
    def versions(course_id: UUID, lesson_id: UUID, user: User = Depends(dependencies.current_user),
                 session: Session = Depends(dependencies.database)):
        owned_lesson(session, course_id, lesson_id, user)
        rows = session.scalars(select(LessonVersion).where(LessonVersion.lesson_id == str(lesson_id))
            .order_by(LessonVersion.version_number.desc())).all()
        reviews = {
            r.lesson_version_id: r
            for r in session.scalars(
                select(ReviewResult)
                .where(ReviewResult.lesson_id == str(lesson_id), ReviewResult.target_type == 'LESSON')
                .order_by(ReviewResult.created_at)
            ).all()
        }
        return [dict(id=row.id, version_number=row.version_number, status=row.status, is_active=row.is_active,
            title=row.title, objectives=row.objectives_json, prerequisites=row.prerequisites_json,
            estimated_minutes=row.estimated_minutes, content_markdown=row.content_markdown,
            sections=row.structured_sections_json, source_refs=row.source_refs_json,
            model_provider=row.model_provider, model_name=row.model_name, prompt_version=row.prompt_version,
            fallback_used=row.fallback_used, fallback_reason=row.fallback_reason,
            review=({
                'decision': reviews[row.id].decision,
                'passed': reviews[row.id].passed,
                'revision_round': reviews[row.id].revision_round,
                'findings': reviews[row.id].findings_json,
                'reviewer_model': reviews[row.id].reviewer_model,
            } if row.id in reviews else None)) for row in rows]

    return router
