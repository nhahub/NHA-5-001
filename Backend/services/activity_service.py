"""Owner-scoped diagnostic projections. No prompts, source bodies, credentials or paths."""
from sqlalchemy import select
from Backend.services.trace_safety import safe_diagnostic, configured_secrets
from Database.models.all_models import AIRun, ProcessingJob, GraphCheckpointRef, ReviewResult, LessonVersion, WorkflowTask, AssetVersionLink, Lesson, Module


def course_activity(session, course_id, user_id, settings):
    jobs = session.scalars(select(ProcessingJob).where(ProcessingJob.course_id == str(course_id), ProcessingJob.user_id == str(user_id))
                           .order_by(ProcessingJob.created_at.desc(), ProcessingJob.id).limit(20)).all()
    runs = session.scalars(select(AIRun).where(AIRun.course_id == str(course_id), AIRun.user_id == str(user_id))
                           .order_by(AIRun.created_at.desc(), AIRun.id).limit(50)).all()
    refs = session.scalars(select(GraphCheckpointRef).where(GraphCheckpointRef.course_id == str(course_id), GraphCheckpointRef.user_id == str(user_id))
                           .order_by(GraphCheckpointRef.created_at.desc()).limit(50)).all()
    reviews = session.scalars(select(ReviewResult).where(ReviewResult.course_id == str(course_id))
                              .order_by(ReviewResult.created_at.desc(), ReviewResult.id).limit(50)).all()
    versions = {v.id: v for v in session.scalars(select(LessonVersion).join(Lesson).join(Module).where(
        Module.course_id == str(course_id), LessonVersion.id.in_(
        [r.lesson_version_id for r in runs if r.lesson_version_id]))).all()}
    workflows = session.scalars(select(WorkflowTask).where(WorkflowTask.course_id == str(course_id))
                               .order_by(WorkflowTask.started_at.desc(), WorkflowTask.id).limit(20)).all()
    assets = session.scalars(select(AssetVersionLink).where(AssetVersionLink.course_id == str(course_id))
                            .order_by(AssetVersionLink.created_at.desc()).limit(50)).all()
    latest_reviews = {}
    for review in reviews:
        latest_reviews.setdefault((review.target_type, review.lesson_id), review)
    needs_review = sum(not r.passed for r in latest_reviews.values())
    active = session.scalars(select(ProcessingJob).where(
        ProcessingJob.course_id == str(course_id), ProcessingJob.user_id == str(user_id),
        ProcessingJob.status.in_(["QUEUED", "RUNNING"])
    ).order_by(ProcessingJob.created_at.desc())).all()
    state = "not_started"
    if active:
        state = "generating"
    elif workflows and workflows[0].status == "RUNNING":
        state = "generating"
    elif needs_review:
        state = "needs_review"
    elif jobs:
        state = {"COMPLETED": "completed", "FAILED": "failed", "CANCELLED": "cancelled"}.get(jobs[0].status, "not_started")
    elif runs:
        state = "failed" if runs[0].status == "FAILED" else "completed"
    elif workflows:
        state = {"COMPLETED": "completed", "FAILED": "failed"}.get(workflows[0].status, "not_started")

    def tools(row):
        output = []
        for call in (row.tool_calls_json or [])[:20]:
            if not isinstance(call, dict):
                continue
            request = call.get("request") or {}
            output.append({"name": call.get("tool") or call.get("name") or request.get("name"),
                           "status": call.get("status", "RECORDED"), "result_count": call.get("result_count"),
                           "duration_ms": call.get("duration_ms")})
        return output

    result = {
        "status": state, "summary_scope": "recent_activity", "active_jobs": len(active), "needs_review": needs_review,
        "limits": {"jobs": 20, "runs": 50, "reviews": 50, "checkpoints": 50},
        "jobs": [{"id": j.id, "lesson_id": j.lesson_id, "type": j.job_type, "status": j.status,
                  "stage": j.current_stage, "completed_units": j.completed_units, "total_units": j.total_units,
                  "error": j.error_message, "updated_at": j.updated_at.isoformat() if j.updated_at else None} for j in jobs],
        "runs": [{"id": r.id, "job_id": r.job_id, "checkpoint_ref_id": r.checkpoint_ref_id,
                  "lesson_version_id": r.lesson_version_id,
                  "content_version": versions[r.lesson_version_id].version_number if r.lesson_version_id in versions else None,
                  "source_versions": [{k: ref.get(k) for k in ("document_id", "source_version", "correction_version", "page_number")}
                                      for ref in (versions[r.lesson_version_id].source_refs_json or [])[:50] if isinstance(ref, dict)]
                                     if r.lesson_version_id in versions else [],
                  "role": r.agent_role, "node": r.node_name, "provider": r.provider, "model": r.model,
                  "prompt_version": r.prompt_version, "status": r.status, "inference_policy": r.inference_policy,
                  "error": r.error_message,
                  "fallback_used": r.fallback_used, "fallback_reason": r.fallback_reason,
                  "duration_ms": r.duration_ms, "tools": tools(r),
                  "nodes": (r.usage_json or {}).get("nodes", []),
                  "model_calls": [{k: c.get(k) for k in ("event_id", "provider", "model", "cached", "attempted_providers", "fallback_reason")}
                                  for c in (r.usage_json or {}).get("model_calls", []) if isinstance(c, dict)],
                  "cached": bool((r.usage_json or {}).get("model_call", {}).get("cached", False))} for r in runs],
        "checkpoints": [{"id": r.id, "job_id": r.job_id, "graph": r.graph_name, "status": r.status,
                         "checkpoint_id": r.last_checkpoint_id} for r in refs],
        "workflow_tasks": [{"id": t.id, "type": t.task_type, "status": t.status, "error": t.error_log} for t in workflows],
        "assets": [{"id": a.id, "job_id": a.job_id, "lesson_id": a.lesson_id, "lesson_version_id": a.lesson_version_id,
                    "type": a.asset_type, "status": a.status, "source_version": a.source_version, "is_stale": a.is_stale} for a in assets],
        "reviews": [{"id": r.id, "run_id": r.ai_run_id, "lesson_id": r.lesson_id,
                     "lesson_version_id": r.lesson_version_id, "target": r.target_type, "decision": r.decision,
                     "passed": r.passed, "revision_round": r.revision_round, "finding_count": len(r.findings_json or [])} for r in reviews],
    }
    return safe_diagnostic(result, configured_secrets(settings))
