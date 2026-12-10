"""Owner-authorized metadata and downloads for existing source documents."""

import os
from datetime import datetime
from pathlib import PureWindowsPath
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, UploadFile, File, Header
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool
from Backend.core.config import settings
from Backend.services.document_service import save_documents, remove_document, summary, revisions

from Backend.auth import AuthDependencies
from Backend.courses import owned_course
from Backend.services.storage_service import StorageService
from Database.models.all_models import Document, DocumentRevision, User


class DocumentMetadata(BaseModel):
    id: str
    course_id: str
    filename: str
    page_count: int
    file_size_bytes: int
    upload_status: str
    created_at: datetime
    download_url: str
    source_version: int = 1
    pending_version: int | None = None
    affected_lesson_ids: list[str] = []


def document_router(dependencies: AuthDependencies, storage: StorageService, app_settings=None) -> APIRouter:
    config = app_settings or settings
    router = APIRouter(prefix="/courses", tags=["Source documents"])

    async def validate_files(files):
        from AI_Modules.Extraction.pdf_validator import PDFValidator
        validated = []
        for file in files:
            name = PureWindowsPath(file.filename or "").name
            if not name.lower().endswith(".pdf") or len(name) > 255:
                raise HTTPException(400, "Use a PDF filename of at most 255 characters")
            content = await file.read(config.MAX_UPLOAD_SIZE_MB * 1024 * 1024 + 1)
            if len(content) > config.MAX_UPLOAD_SIZE_MB * 1024 * 1024:
                raise HTTPException(413, f"Each PDF must be at most {config.MAX_UPLOAD_SIZE_MB} MB")
            result = await run_in_threadpool(PDFValidator(max_pages=config.MAX_PAGES_TOTAL).validate, content)
            if not result.is_valid:
                raise HTTPException(400, result.error_message)
            validated.append((name, content, result.page_count))
        return validated

    @router.post("/{course_id}/documents", status_code=201)
    async def upload(course_id: UUID, files: list[UploadFile] = File(...),
                     user: User = Depends(dependencies.current_user),
                     session: Session = Depends(dependencies.database)):
        try:
            owned_course(session, course_id, user.id)
            if not 1 <= len(files) <= config.MAX_DOCUMENTS_PER_COURSE:
                raise HTTPException(400, f"Upload 1-{config.MAX_DOCUMENTS_PER_COURSE} PDF files")
            validated = await validate_files(files)
            return await run_in_threadpool(save_documents, session, storage, config, course_id, user.id, validated)
        finally:
            for file in files:
                await file.close()

    @router.get("/{course_id}/documents/summary")
    def upload_summary(course_id: UUID, user: User = Depends(dependencies.current_user),
                       session: Session = Depends(dependencies.database)):
        return summary(session, owned_course(session, course_id, user.id), config)

    @router.delete("/{course_id}/documents/{document_id}")
    def remove(course_id: UUID, document_id: UUID, user: User = Depends(dependencies.current_user),
               session: Session = Depends(dependencies.database)):
        owned_course(session, course_id, user.id)
        return remove_document(session, storage, course_id, document_id, user.id)

    @router.put("/{course_id}/documents/{document_id}")
    async def replace(course_id: UUID, document_id: UUID, file: UploadFile = File(...),
                      user: User = Depends(dependencies.current_user),
                      session: Session = Depends(dependencies.database)):
        try:
            owned_course(session, course_id, user.id)
            if not session.scalar(select(Document.id).where(Document.id == str(document_id), Document.course_id == str(course_id))):
                raise HTTPException(404, "Document not found")
            validated = await validate_files([file])
            return await run_in_threadpool(save_documents, session, storage, config, course_id, user.id, validated, document_id)
        finally:
            await file.close()

    @router.get("/{course_id}/documents/{document_id}/versions")
    def version_history(course_id: UUID, document_id: UUID, user: User = Depends(dependencies.current_user),
                        session: Session = Depends(dependencies.database)):
        owned_course(session, course_id, user.id)
        document = session.scalar(select(Document).where(Document.id == str(document_id), Document.course_id == str(course_id)))
        if not document:
            raise HTTPException(404, "Document not found")
        history = revisions(session, document.id)
        if not history:
            return [{"version_number": 1, "state": "ACTIVE", "filename": PureWindowsPath(document.filename).name,
                     "page_count": document.page_count, "affected_lesson_ids": []}]
        return [{"version_number": r.version_number, "state": r.state, "filename": PureWindowsPath(r.filename).name,
                 "page_count": r.page_count, "affected_lesson_ids": r.affected_lesson_ids,
                 "created_at": r.created_at} for r in history]

    @router.post("/{course_id}/process", status_code=202)
    def process(course_id: UUID, request: Request,
                idempotency_key: str | None = Header(default=None, max_length=128),
                user: User = Depends(dependencies.current_user),
                session: Session = Depends(dependencies.database)):
        from Backend.services.job_coordinator import enqueue
        from Backend.jobs import job_response
        owned_course(session, course_id, user.id)
        if not request.app.state.jobs.available():
            raise HTTPException(503, "Jobs require a migrated, file-backed SQLite database")
        try:
            job = enqueue(session, course_id, user.id, "CONTENT", key=idempotency_key)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        result = job_response(job)
        request.app.state.jobs.start()
        return result

    @router.get("/{course_id}/documents", response_model=list[DocumentMetadata])
    def list_documents(course_id: UUID, request: Request, response: Response,
                       limit: int = Query(default=20, ge=1, le=100),
                       offset: int = Query(default=0, ge=0),
                       user: User = Depends(dependencies.current_user),
                       session: Session = Depends(dependencies.database)):
        owned_course(session, course_id, user.id)
        documents = session.scalars(select(Document).where(Document.course_id == str(course_id))
                                    .order_by(Document.created_at, Document.id)
                                    .offset(offset).limit(limit)).all()
        response.headers["Cache-Control"] = "private, no-store"
        # An explicit public schema excludes storage paths and internal hashes.
        return [DocumentMetadata(
            id=document.id, course_id=document.course_id,
            filename=PureWindowsPath(document.filename).name or f"{document.id}.pdf",
            page_count=document.page_count, file_size_bytes=document.file_size_bytes,
            upload_status=document.upload_status, created_at=document.created_at,
            source_version=next((r.version_number for r in revisions(session, document.id) if r.state == "ACTIVE"), 1),
            pending_version=next((r.version_number for r in revisions(session, document.id) if r.state == "PENDING"), None),
            affected_lesson_ids=next((r.affected_lesson_ids for r in revisions(session, document.id) if r.state == "PENDING"), []),
            download_url=request.url_for("download_source_document", course_id=document.course_id,
                                         document_id=document.id).path,
        ) for document in documents]

    @router.get("/{course_id}/documents/{document_id}/download",
                name="download_source_document",
                response_class=StreamingResponse,
                responses={200: {"content": {"application/pdf": {}}}})
    def download(course_id: UUID, document_id: UUID,
                 version: int | None = Query(default=None, ge=1),
                 user: User = Depends(dependencies.current_user),
                 session: Session = Depends(dependencies.database)):
        # Authorization precedes metadata and filesystem access.
        owned_course(session, course_id, user.id)
        document = session.scalar(select(Document).where(
            Document.id == str(document_id), Document.course_id == str(course_id)))
        if document is None:
            raise HTTPException(404, "Document not found")
        source_path = document.file_path
        if version is not None:
            revision = session.scalar(select(DocumentRevision).where(
                DocumentRevision.document_id == document.id, DocumentRevision.version_number == version))
            if revision:
                source_path = revision.file_path
            elif version != 1 or revisions(session, document.id):
                raise HTTPException(404, "Source revision not found")
        try:
            path = storage.get_document_path(str(course_id), source_path)
            if path is None:
                raise HTTPException(404, "Document not found")
            # Open before sending response headers so missing/inaccessible files
            # have a controlled response; stream bounded chunks from this handle.
            handle = path.open("rb")
        except (OSError, ValueError):
            raise HTTPException(404, "Document not found") from None

        def chunks():
            try:
                while chunk := handle.read(64 * 1024):
                    yield chunk
            finally:
                handle.close()

        try:
            size = os.fstat(handle.fileno()).st_size
        except OSError:
            handle.close()
            raise HTTPException(404, "Document not found") from None
        return StreamingResponse(chunks(), media_type="application/pdf", headers={
            "Content-Disposition": f'attachment; filename="{document_id}.pdf"',
            "Content-Length": str(size),
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        }, background=BackgroundTask(handle.close))

    return router
