"""Version-aware per-lesson video state, staleness tracking, and job linkage (T20)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from Backend.lesson_content import readable_version
from Database.models.all_models import (
    AssetVersionLink,
    Document,
    DocumentRevision,
    Lesson,
    LessonVersion,
    ProcessingJob,
    VideoAsset,
)


def current_lesson_source_version(
    session: Session,
    course_id: str,
    version: Optional[LessonVersion] = None,
) -> int:
    """Resolve active source_version for a lesson's reviewed content or active course docs."""
    max_rev = 1
    if version is not None:
        for ref in version.source_refs_json or []:
            try:
                max_rev = max(max_rev, int(ref.get("source_version", 1)))
            except (TypeError, ValueError):
                pass
    active_revs = session.scalars(
        select(DocumentRevision.version_number)
        .join(Document, DocumentRevision.document_id == Document.id)
        .where(Document.course_id == str(course_id), DocumentRevision.state == "ACTIVE")
    ).all()
    if active_revs:
        max_rev = max(max_rev, max(int(v) for v in active_revs))
    return max_rev


def latest_video_link(session: Session, lesson_id: str) -> Optional[AssetVersionLink]:
    return session.scalar(
        select(AssetVersionLink)
        .where(AssetVersionLink.lesson_id == str(lesson_id), AssetVersionLink.asset_type == "VIDEO")
        .order_by(AssetVersionLink.updated_at.desc(), AssetVersionLink.created_at.desc())
        .limit(1)
    )


def mark_lesson_video_stale(
    session: Session,
    course_id: str,
    lesson_id: str,
    reason: str = "Lesson content changed after video generation; regenerate from the updated reviewed version.",
    current_version_id: Optional[str] = None,
) -> int:
    """Mark existing completed VIDEO AssetVersionLinks stale without deleting VideoAsset files."""
    links = session.scalars(
        select(AssetVersionLink).where(
            AssetVersionLink.course_id == str(course_id),
            AssetVersionLink.lesson_id == str(lesson_id),
            AssetVersionLink.asset_type == "VIDEO",
        )
    ).all()
    updated = 0
    for link in links:
        if current_version_id and link.lesson_version_id == str(current_version_id):
            continue
        if link.video_asset_id or link.status in ("completed", "stale"):
            link.is_stale = True
            link.status = "stale"
            link.stale_reason = reason
            updated += 1
    return updated


def upsert_video_asset_link(
    session: Session,
    course_id: str,
    lesson_id: str,
    *,
    lesson_version_id: Optional[str],
    source_version: int = 1,
    video_asset_id: Optional[str] = None,
    job_id: Optional[str] = None,
    status: str = "completed",
    is_stale: bool = False,
    stale_reason: Optional[str] = None,
) -> AssetVersionLink:
    link = latest_video_link(session, lesson_id)
    if link is None:
        link = AssetVersionLink(
            course_id=str(course_id),
            lesson_id=str(lesson_id),
            asset_type="VIDEO",
            video_asset_id=str(video_asset_id) if video_asset_id else None,
            lesson_version_id=str(lesson_version_id) if lesson_version_id else None,
            source_version=max(1, int(source_version or 1)),
            job_id=str(job_id) if job_id else None,
            status=status,
            is_stale=is_stale,
            stale_reason=stale_reason,
        )
        session.add(link)
    else:
        if video_asset_id is not None:
            link.video_asset_id = str(video_asset_id)
        if lesson_version_id is not None:
            link.lesson_version_id = str(lesson_version_id)
        link.source_version = max(1, int(source_version or 1))
        if job_id is not None:
            link.job_id = str(job_id)
        link.status = status
        link.is_stale = is_stale
        link.stale_reason = stale_reason
    session.flush()
    return link


def get_lesson_video_status(
    session: Session,
    course_id: str | Any,
    lesson: Lesson,
) -> dict[str, Any]:
    """
    Compute deterministic per-lesson video status across jobs, VideoAsset, and AssetVersionLink:
    returns one of: not_requested | queued | running | completed | failed | stale.
    """
    cid = str(course_id)
    lid = str(lesson.id)
    asset = session.scalar(select(VideoAsset).where(VideoAsset.lesson_id == lid).limit(1))
    link = latest_video_link(session, lid)
    job = session.scalar(
        select(ProcessingJob)
        .where(
            ProcessingJob.course_id == cid,
            ProcessingJob.job_type == "VIDEO_GEN",
            ProcessingJob.lesson_id == lid,
        )
        .order_by(ProcessingJob.created_at.desc())
        .limit(1)
    )
    ready_version = readable_version(session, lesson)

    # Check live staleness: newer reviewed version or newer source version or persisted stale flag.
    is_stale = False
    stale_reason: Optional[str] = None
    based_on_earlier = False
    has_completed_asset = bool(asset and asset.generation_status == "COMPLETED")
    if has_completed_asset and link is not None:
        if link.is_stale or link.status == "stale":
            is_stale = True
            based_on_earlier = True
            stale_reason = link.stale_reason or "Lesson content changed after video generation."
        elif ready_version is not None and link.lesson_version_id and link.lesson_version_id != ready_version.id:
            is_stale = True
            based_on_earlier = True
            stale_reason = "Video is based on an earlier reviewed lesson version."
        elif ready_version is not None:
            active_src_ver = current_lesson_source_version(session, cid, ready_version)
            if active_src_ver > (link.source_version or 1):
                is_stale = True
                based_on_earlier = True
                stale_reason = "Source document revision changed after video generation."

    if job and job.status == "RUNNING":
        status = "running"
    elif job and job.status == "QUEUED":
        status = "queued"
    elif has_completed_asset:
        status = "stale" if is_stale else "completed"
    elif (
        (job and job.status == "FAILED")
        or (asset and asset.generation_status == "FAILED")
        or (link and link.status == "failed")
    ):
        status = "failed"
    else:
        status = "not_requested"

    return {
        "status": status,
        "lesson_version_id": link.lesson_version_id if link else (ready_version.id if ready_version else None),
        "ready_lesson_version_id": ready_version.id if ready_version else None,
        "source_version": link.source_version if link else current_lesson_source_version(session, cid, ready_version),
        "is_stale": is_stale,
        "based_on_earlier_version": based_on_earlier,
        "stale_reason": stale_reason,
        "job_id": job.id if job else (link.job_id if link else None),
        "has_video": bool(asset and asset.video_path and Path(asset.video_path).exists()),
    }
