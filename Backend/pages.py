"""Owned page previews and optimistic, audited corrections before approval."""
from datetime import datetime, timezone
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select, delete
from sqlalchemy.orm import Session

from Backend.auth import AuthDependencies
from Backend.courses import owned_course
from Backend.services.document_service import lock_course
from Database.models.all_models import (User, Document, DocumentPage, DocumentRevision,
    ProcessingJob, WorkflowTask, ContentChunk, Concept, Module, GraphCheckpointRef)


def active_pages(session, course_id):
    docs = session.scalars(select(Document).where(Document.course_id == str(course_id))).all()
    versions = {r.document_id: r.version_number for r in session.scalars(select(DocumentRevision)
        .where(DocumentRevision.document_id.in_([d.id for d in docs]), DocumentRevision.state == "ACTIVE"))}
    rows = session.scalars(select(DocumentPage).where(DocumentPage.document_id.in_([d.id for d in docs]))
        .order_by(DocumentPage.document_id, DocumentPage.page_number)).all()
    return docs, [r for r in rows if r.source_version == versions.get(r.document_id, 1)]


def page_json(row, filename):
    flags = row.quality_flags_json or {}
    return dict(id=row.id, document_id=row.document_id, filename=filename,
        source_version=row.source_version, page_number=row.page_number,
        original_text=row.extracted_text,
        refined_text=row.refined_text,
        text=row.corrected_text if row.corrected_text is not None else (row.refined_text if row.refined_text is not None else row.extracted_text),
        corrected=row.corrected_text is not None, correction_version=flags.get("correction_version", 0),
        correction_history=flags.get("correction_history", []),
        method=row.extraction_method, classification=row.page_classification,
        confidence=row.confidence, needs_review=row.needs_review, quality_flags=flags)


class PageCorrection(BaseModel):
    text: str = Field(max_length=200000)
    source_version: int = Field(ge=1)
    correction_version: int = Field(ge=0)
    confirm_blank: bool = False


def pages_router(dependencies: AuthDependencies):
    router = APIRouter(prefix="/courses", tags=["Page review"])

    @router.get("/{course_id}/pages")
    def preview(course_id: UUID, user: User = Depends(dependencies.current_user),
                session: Session = Depends(dependencies.database)):
        course = owned_course(session, course_id, user.id)
        docs, rows = active_pages(session, course.id)
        filenames = {d.id: d.filename for d in docs}
        busy = bool(session.scalar(select(ProcessingJob.id).where(ProcessingJob.course_id == course.id,
            ProcessingJob.status.in_(("QUEUED", "RUNNING")))))
        return dict(total_pages=sum(d.page_count for d in docs), completed_pages=len(rows),
            needs_review=sum(r.needs_review for r in rows), busy=busy,
            can_correct=not busy and course.status in ("FAILED", "UPLOADED"),
            pages=[page_json(r, filenames[r.document_id]) for r in rows])

    @router.patch("/{course_id}/pages/{page_id}")
    def correct(course_id: UUID, page_id: UUID, payload: PageCorrection,
                user: User = Depends(dependencies.current_user), session: Session = Depends(dependencies.database)):
        owned_course(session, course_id, user.id)
        course = lock_course(session, course_id, user.id)
        docs, rows = active_pages(session, course.id)
        row = next((r for r in rows if r.id == str(page_id)), None)
        if row is None:
            raise HTTPException(404, "Active source page not found")
        if course.status not in ("FAILED", "UPLOADED"):
            raise HTTPException(409, "Only unapproved, idle courses can be corrected")
        flags = dict(row.quality_flags_json or {})
        revision = flags.get("correction_version", 0)
        if payload.source_version != row.source_version or payload.correction_version != revision:
            raise HTTPException(409, "Page changed; reload before saving")
        text = payload.text.strip()
        if not text and not payload.confirm_blank:
            raise HTTPException(422, "Confirm that this page intentionally contains no usable text")
        history = list(flags.get("correction_history", []))
        history.append(dict(version=revision + 1, text=text, user_id=user.id,
            saved_at=datetime.now(timezone.utc).isoformat(), confirmed_blank=payload.confirm_blank))
        flags.update(correction_version=revision + 1, correction_history=history, manually_reviewed=True)
        row.corrected_text, row.needs_review, row.quality_flags_json = text, False, flags
        # Only unapproved drafts are invalidated. Approved lessons/assets remain immutable here.
        for module in session.scalars(select(Module).where(Module.course_id == course.id)).all():
            session.delete(module)
        session.flush()
        session.execute(delete(Concept).where(Concept.course_id == course.id))
        session.execute(delete(ContentChunk).where(ContentChunk.document_id.in_([d.id for d in docs])))
        for task in session.scalars(select(WorkflowTask).where(WorkflowTask.course_id == course.id,
                WorkflowTask.task_type.in_(("EXTRACTION", "COURSE_DESIGN")), WorkflowTask.status == "COMPLETED")):
            task.status = "INVALIDATED"
        course.status = "FAILED"
        for reference in session.scalars(select(GraphCheckpointRef).where(GraphCheckpointRef.course_id == course.id,
                GraphCheckpointRef.status != "COMPLETED")):
            reference.status = "SUPERSEDED"
        for doc in docs:
            doc.upload_status = "NEEDS_REVIEW" if any(r.needs_review for r in rows if r.document_id == doc.id) else "PAGES_EXTRACTED"
        session.commit()
        return page_json(row, next(d.filename for d in docs if d.id == row.document_id))

    return router
