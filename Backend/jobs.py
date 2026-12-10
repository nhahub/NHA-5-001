"""Owner-scoped durable job status and cooperative cancellation."""
from uuid import UUID
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session
from Backend.courses import owned_course
from Backend.services.job_coordinator import cancel_job
from Database.models.all_models import ProcessingJob, User, GraphCheckpointRef, AIRun
from Backend.core.config import settings
from Backend.services.activity_service import course_activity
from Backend.services.trace_safety import safe_diagnostic, configured_secrets


def job_response(job):
    return safe_diagnostic({"job_id": job.id, "course_id": job.course_id, "lesson_id": job.lesson_id,
            "job_type": job.job_type, "status": job.status,
            "current_stage": job.current_stage, "cancel_requested": job.cancel_requested,
            "error_message": job.error_message,
            "total_units": job.total_units, "completed_units": job.completed_units,
            "result_summary": job.result_summary_json or {}}, configured_secrets(settings))


def job_router(dependencies):
    router = APIRouter(prefix="/courses", tags=["Jobs"])

    @router.get("/{course_id}/activity")
    def activity(course_id: UUID, user: User = Depends(dependencies.current_user),
                 session: Session = Depends(dependencies.database)):
        owned_course(session, course_id, user.id)
        return course_activity(session, course_id, user.id, settings)

    @router.get("/{course_id}/graph")
    def graph_status(course_id: UUID, user: User = Depends(dependencies.current_user),
                     session: Session = Depends(dependencies.database)):
        owned_course(session, course_id, user.id)
        ref = session.scalar(
            select(GraphCheckpointRef)
            .where(
                GraphCheckpointRef.course_id == str(course_id),
                GraphCheckpointRef.user_id == user.id,
                GraphCheckpointRef.graph_name == "course_workflow",
            )
            .order_by(GraphCheckpointRef.created_at.desc())
            .limit(1)
        )
        if ref is None:
            ref = session.scalar(
                select(GraphCheckpointRef)
                .where(GraphCheckpointRef.course_id == str(course_id), GraphCheckpointRef.user_id == user.id)
                .order_by(GraphCheckpointRef.created_at.desc())
                .limit(1)
            )
        if ref is None:
            return {"status": "NOT_STARTED", "runs": []}
        runs = session.scalars(select(AIRun).where(AIRun.checkpoint_ref_id == ref.id)
            .order_by(AIRun.created_at).limit(30)).all()
        return safe_diagnostic({"status": ref.status, "job_id": ref.job_id, "checkpoint_id": ref.last_checkpoint_id,
                "runs": [{"node": row.node_name, "provider": row.provider, "model": row.model,
                    "status": row.status, "fallback_used": row.fallback_used,
                    "tool_calls": row.tool_calls_json} for row in runs]}, configured_secrets(settings))

    def owned_job(session, course_id, job_id, user):
        owned_course(session, course_id, user.id)
        job = session.scalar(select(ProcessingJob).where(ProcessingJob.id == str(job_id),
            ProcessingJob.course_id == str(course_id), ProcessingJob.user_id == user.id))
        if not job:
            raise HTTPException(404, "Job not found")
        return job

    @router.get("/{course_id}/jobs/{job_id}")
    def get_job(course_id: UUID, job_id: UUID, user: User = Depends(dependencies.current_user),
                session: Session = Depends(dependencies.database)):
        return job_response(owned_job(session, course_id, job_id, user))

    @router.post("/{course_id}/jobs/{job_id}/cancel")
    def cancel(course_id: UUID, job_id: UUID, user: User = Depends(dependencies.current_user),
               session: Session = Depends(dependencies.database)):
        return job_response(cancel_job(session, owned_job(session, course_id, job_id, user)))

    return router
