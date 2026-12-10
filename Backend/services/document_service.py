"""Serialized document mutations and immutable source revision history."""
import asyncio
import logging
from uuid import uuid4
from fastapi import HTTPException
from sqlalchemy import delete, select, update
from Database.models.all_models import (Course, Document, DocumentRevision, ProcessingJob,
                                        ContentChunk, Concept, Lesson, Module)

logger = logging.getLogger(__name__)
EDITABLE = ("DRAFT", "UPLOADED")
VERSIONABLE = ("APPROVED", "ACTIVE", "ASSETS_FAILED")
FIELDS = ("filename", "file_path", "file_hash_sha256", "page_count", "file_size_bytes")


def revisions(session, document_id):
    return session.scalars(select(DocumentRevision).where(DocumentRevision.document_id == document_id)
                           .order_by(DocumentRevision.version_number)).all()


def effective_pages(session, docs):
    total = 0
    for doc in docs:
        pending = next((r for r in reversed(revisions(session, doc.id)) if r.state == "PENDING"), None)
        total += pending.page_count if pending else doc.page_count
    return total


def summary(session, course, config):
    docs = session.scalars(select(Document).where(Document.course_id == course.id)).all()
    busy = session.scalar(select(ProcessingJob.id).where(ProcessingJob.course_id == course.id,
        ProcessingJob.status.in_(("QUEUED", "RUNNING")))) is not None
    editable = course.status in EDITABLE and not busy
    return {"total_files": len(docs), "total_pages": sum(d.page_count for d in docs),
            "proposed_total_pages": effective_pages(session, docs),
            "max_files": config.MAX_DOCUMENTS_PER_COURSE, "max_pages": config.MAX_PAGES_TOTAL,
            "max_file_size_bytes": config.MAX_UPLOAD_SIZE_MB * 1024 * 1024,
            "can_upload": editable and len(docs) < config.MAX_DOCUMENTS_PER_COURSE,
            "can_remove": editable,
            "can_replace": not busy and course.status in (*EDITABLE, *VERSIONABLE),
            "reason": ("Wait for the active processing job to finish." if busy else
                       "Sources are locked after processing; replacements are saved as pending revisions." if not editable else
                       "File limit reached. Remove or replace a PDF to continue." if len(docs) >= config.MAX_DOCUMENTS_PER_COURSE else "")}


def lock_course(session, course_id, user_id):
    result = session.execute(update(Course).where(Course.id == str(course_id), Course.user_id == user_id)
                             .values(updated_at=Course.updated_at))
    if result.rowcount != 1:
        raise HTTPException(404, "Course not found")
    course = session.get(Course, str(course_id), populate_existing=True)
    if session.scalar(select(ProcessingJob.id).where(ProcessingJob.course_id == course.id,
        ProcessingJob.status.in_(("QUEUED", "RUNNING")))):
        raise HTTPException(409, "Wait for the active processing job to finish")
    return course


def affected_lessons(session, document):
    chunk_ids = set(session.scalars(select(ContentChunk.id).where(ContentChunk.document_id == document.id)))
    concepts = session.scalars(select(Concept).where(Concept.course_id == document.course_id)).all()
    affected = {c.id for c in concepts if chunk_ids.intersection(c.source_chunk_ids or [])}
    while True:
        expanded = affected | {c.id for c in concepts if affected.intersection(c.prerequisite_concept_ids or [])}
        if expanded == affected:
            break
        affected = expanded
    lessons = session.scalars(select(Lesson).join(Module).where(Module.course_id == document.course_id)).all()
    return [l.id for l in lessons if chunk_ids.intersection(l.source_chunk_ids or [])
            or affected.intersection(l.target_concept_ids or [])]


def save_documents(session, storage, config, course_id, user_id, validated, replace_id=None):
    """Called in a worker thread: never await uploads while holding a DB write lock."""
    saved = []
    try:
        course = lock_course(session, course_id, user_id)
        docs = session.scalars(select(Document).where(Document.course_id == course.id)).all()
        target = next((d for d in docs if d.id == str(replace_id)), None) if replace_id else None
        if replace_id and not target:
            raise HTTPException(404, "Document not found")
        if course.status not in (EDITABLE if not target else (*EDITABLE, *VERSIONABLE)):
            raise HTTPException(409, "Sources cannot be changed in the current course state")
        others = [d for d in docs if d is not target]
        if len(others) + len(validated) > config.MAX_DOCUMENTS_PER_COURSE:
            raise HTTPException(400, f"Maximum {config.MAX_DOCUMENTS_PER_COURSE} files per course")
        pages = effective_pages(session, others) + sum(count for _, _, count in validated)
        if pages > config.MAX_PAGES_TOTAL:
            raise HTTPException(400, f"Maximum {config.MAX_PAGES_TOTAL} total pages per course; replacement/upload would use {pages}")
        ids, pending, version = [], False, None
        for name, content, count in validated:
            identifier = str(uuid4())
            # Register the expected path before writing, so partial writes are cleaned up too.
            path = storage.get_upload_dir(course.id) / (identifier + ".pdf")
            saved.append(path)
            path = asyncio.run(storage.save_upload(course.id, identifier + ".pdf", content))
            values = dict(filename=name, file_path=path.relative_to(storage.base_dir).as_posix(),
                          file_hash_sha256=storage.compute_sha256(content), page_count=count,
                          file_size_bytes=len(content))
            if target:
                history = revisions(session, target.id)
                if not history:
                    history = [DocumentRevision(document_id=target.id, version_number=1, state="ACTIVE",
                        **{field: getattr(target, field) for field in FIELDS})]
                    session.add(history[0])
                version = max(r.version_number for r in history) + 1
                pending = course.status not in EDITABLE
                for old in history:
                    if old.state == "PENDING":
                        old.state = "SUPERSEDED"
                    elif old.state == "ACTIVE" and not pending:
                        old.state = "ARCHIVED"
                session.add(DocumentRevision(document_id=target.id, version_number=version,
                    state="PENDING" if pending else "ACTIVE", **values,
                    affected_lesson_ids=affected_lessons(session, target) if pending else []))
                if not pending:
                    for field, value in values.items():
                        setattr(target, field, value)
                    target.upload_status = "UPLOADED"
                ids.append(target.id)
            else:
                session.add(Document(id=identifier, course_id=course.id, **values, upload_status="UPLOADED"))
                ids.append(identifier)
        if course.status in EDITABLE:
            course.status = "UPLOADED"
        session.commit()
        return {"document_ids": ids, "total_files": len(others) + len(validated), "total_pages": pages,
                "source_version": version, "pending_reprocessing": pending}
    except Exception:
        session.rollback()
        for path in saved:
            path.unlink(missing_ok=True)
        raise


def remove_document(session, storage, course_id, document_id, user_id):
    try:
        course = lock_course(session, course_id, user_id)
        document = session.scalar(select(Document).where(Document.id == str(document_id), Document.course_id == course.id))
        if not document:
            raise HTTPException(404, "Document not found")
        if course.status not in EDITABLE:
            raise HTTPException(409, "Removal is allowed only before processing")
        paths = {document.file_path, *(r.file_path for r in revisions(session, document.id))}
        resolved = [storage.get_document_path(course.id, path) for path in paths]
        session.execute(delete(DocumentRevision).where(DocumentRevision.document_id == document.id))
        session.delete(document)
        session.flush()
        remaining = session.scalars(select(Document).where(Document.course_id == course.id)).all()
        course.status = "UPLOADED" if remaining else "DRAFT"
        session.commit()
    except Exception:
        session.rollback()
        raise
    # DB commit precedes cleanup: a failed transaction must never lose an active source.
    for path in resolved:
        if path:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                logger.warning("Removed document file requires later cleanup: %s", path)
    return {"total_files": len(remaining), "total_pages": sum(d.page_count for d in remaining)}
