"""Durable worker jobs; graph state/approval checkpoints belong to LangGraph.

One dispatcher per SQLite file (OS lock), two worker threads, one active job per
course. Restart replays unfinished stages, never completed stage outputs.
Cancellation is cooperative at stage/lesson boundaries, not a thread kill.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import logging
import os
import threading
from uuid import UUID

from sqlalchemy import inspect, select, update
from sqlalchemy.orm import sessionmaker

from Database.models.all_models import Course, ProcessingJob, WorkflowTask, _utcnow

ACTIVE = ("QUEUED", "RUNNING")
TERMINAL = ("COMPLETED", "FAILED", "CANCELLED")
logger = logging.getLogger(__name__)


class JobCancelled(Exception):
    pass


def recover_jobs(session):
    """Only call while holding the dispatcher lock or with ALL workers stopped."""
    jobs = session.scalars(select(ProcessingJob).where(ProcessingJob.status.in_(ACTIVE))).all()
    for job in jobs:
        if job.cancel_requested:
            job.status = "CANCELLED"
            job.completed_at = _utcnow()
            if job.job_type == "CONTENT":
                session.get(Course, job.course_id).status = "FAILED"
        else:
            job.status = "QUEUED"
            job.started_at = None
        job.updated_at = _utcnow()
        # Do not touch completed outputs or graph checkpoint contents.
        for task in session.scalars(select(WorkflowTask).where(
            WorkflowTask.course_id == job.course_id, WorkflowTask.status.in_(("PENDING", "RUNNING"))
        )):
            task.status = "CANCELLED" if job.cancel_requested else "FAILED"
            task.completed_at = _utcnow()
            task.error_log = "Worker interrupted; completed stages retained."
    session.commit()
    return len(jobs)


def enqueue(session, course_id, user_id, job_type, lesson_id=None, key=None):
    """Serialize on course row before checking idempotency and active work."""
    course_id, user_id = str(course_id), str(user_id)
    claim = session.execute(update(Course).where(Course.id == course_id, Course.user_id == user_id)
                            .values(updated_at=Course.updated_at))
    if claim.rowcount != 1:
        raise ValueError("Course not found")
    try:
        if key:
            existing = session.scalar(select(ProcessingJob).where(
                ProcessingJob.course_id == course_id, ProcessingJob.idempotency_key == key))
            if existing:
                if existing.job_type != job_type or existing.lesson_id != lesson_id:
                    raise ValueError("Idempotency key was used for a different request")
                session.commit()
                return existing
        active = session.scalar(select(ProcessingJob).where(
            ProcessingJob.course_id == course_id, ProcessingJob.status.in_(ACTIVE)))
        if active:
            if active.job_type == job_type and active.lesson_id == lesson_id:
                session.commit()
                return active
            raise ValueError("Another job is active for this course")
        course = session.get(Course, course_id, populate_existing=True)
        if job_type == "CONTENT":
            if course.status not in ("UPLOADED", "FAILED"):
                raise ValueError("Upload documents first, or retry a failed workflow")
            course.status = "EXTRACTING"
        elif job_type in ("VIDEO_GEN", "LESSON_WRITING"):
            if job_type == "VIDEO_GEN" and not lesson_id:
                raise ValueError("lesson_id is required; batch course-wide video generation is disabled")
            if course.status != "APPROVED":
                raise ValueError("Course must be approved before generating lesson content or videos")
        else:
            raise ValueError("Unsupported job type")
        job = ProcessingJob(course_id=course_id, user_id=user_id, job_type=job_type,
                            lesson_id=lesson_id, idempotency_key=key, status="QUEUED")
        session.add(job)
        session.commit()
        session.refresh(job)
        return job
    except Exception:
        session.rollback()
        raise


def cancel_job(session, job):
    # Atomic update avoids racing the worker's terminal transition.
    session.execute(update(ProcessingJob).where(ProcessingJob.id == job.id,
        ProcessingJob.status.in_(ACTIVE)).values(cancel_requested=True))
    session.commit()
    session.refresh(job)
    return job


class JobCoordinator:
    def __init__(self, engine, storage, app_settings=None):
        self.engine, self.storage = engine, storage
        self.settings = app_settings
        self.factory = sessionmaker(bind=engine, expire_on_commit=False)
        self.stop_event = threading.Event()
        self.guard = threading.Lock()
        self.thread = None

    def start(self):
        with self.guard:
            if self.thread and self.thread.is_alive():
                return
            if not self.available():
                return
            self.stop_event.clear()
            self.thread = threading.Thread(target=self._dispatch, name="eduvance-jobs", daemon=True)
            self.thread.start()

    def available(self):
        return (self.engine.dialect.name == "sqlite"
                and self.engine.url.database not in (None, "", ":memory:")
                and "processing_jobs" in inspect(self.engine).get_table_names())

    def close(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join()

    def _lock(self):
        database = self.engine.url.database
        if self.engine.dialect.name != "sqlite":
            raise RuntimeError("Job coordinator currently requires SQLite")
        if not database or database == ":memory:":
            return None
        path = Path(database).resolve().with_suffix(".jobs.lock")
        handle = path.open("a+b")
        try:
            handle.seek(0, 2)
            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return handle
        except OSError:
            handle.close()
            raise

    def _dispatch(self):
        handle = None
        try:
            while not self.stop_event.is_set():
                try:
                    handle = self._lock()
                    break
                except OSError:
                    self.stop_event.wait(0.2)
            if self.stop_event.is_set():
                return
            with self.factory() as session:
                recover_jobs(session)
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="eduvance-worker") as pool:
                running = set()
                while not self.stop_event.is_set():
                    finished = {f for f in running if f.done()}
                    for future in finished:
                        try:
                            future.result()
                        except Exception:
                            logger.exception("Worker finalization failed; job retained for restart recovery")
                    running -= finished
                    if len(running) < 2:
                        with self.factory() as session:
                            job = session.scalar(select(ProcessingJob).where(ProcessingJob.status == "QUEUED")
                                .order_by(ProcessingJob.created_at, ProcessingJob.id))
                            if job:
                                job.status = "RUNNING"
                                job.started_at = _utcnow()
                                session.commit()
                                running.add(pool.submit(self._execute, job.id))
                    self.stop_event.wait(0.1)
        except Exception:
            logger.exception("Job dispatcher stopped; durable queued jobs are retained")
        finally:
            if handle:
                handle.close()

    def _execute(self, job_id):
        from Backend.services.workflow_controller import WorkflowController
        with self.factory() as session:
            job = session.get(ProcessingJob, job_id)
            course_id, kind, lesson_id = job.course_id, job.job_type, job.lesson_id

            def checkpoint(stage):
                # The controller invokes this outside its output transactions.
                session.expire_all()
                current = session.get(ProcessingJob, job_id)
                if current.cancel_requested:
                    raise JobCancelled()
                current.current_stage = stage
                session.commit()

            try:
                checkpoint("STARTING")
                controller = WorkflowController(self.settings)
                if kind == "CONTENT":
                    controller.run_content(session, UUID(course_id), self.storage, checkpoint=checkpoint)
                    session.expire_all()
                    if session.get(Course, course_id).status != "APPROVED":
                        raise RuntimeError("Content stages failed")
                elif kind == "VIDEO_GEN":
                    controller.run_video_generation(session, UUID(course_id), self.storage,
                        UUID(lesson_id) if lesson_id else None, checkpoint=checkpoint, job_id=job_id)
                elif kind == "LESSON_WRITING":
                    from Backend.services.lesson_writer import run_lesson_batch
                    run_lesson_batch(session, job, checkpoint)
                else:
                    raise RuntimeError("Unsupported persisted job type")
                status, error = "COMPLETED", None
            except JobCancelled:
                session.rollback()
                status, error = "CANCELLED", None
            except Exception:
                session.rollback()
                logger.exception("Job %s failed", job_id)
                status, error = "FAILED", "Processing failed. Retry the job; completed stages are retained."
            # Serialize cancellation/finalization. A completed last stage wins
            # over cancellation received after its last cooperative boundary.
            session.execute(update(ProcessingJob).where(ProcessingJob.id == job_id)
                            .values(updated_at=_utcnow()))
            job = session.get(ProcessingJob, job_id, populate_existing=True)
            if job.cancel_requested and status != "COMPLETED":
                status = "CANCELLED"
            job.status, job.error_message = status, error
            job.completed_at = _utcnow()
            if status != "COMPLETED":
                for task in session.scalars(select(WorkflowTask).where(
                    WorkflowTask.course_id == course_id, WorkflowTask.status.in_(("RUNNING", "PENDING")))):
                    task.status, task.completed_at = status, _utcnow()
                if kind == "CONTENT":
                    session.get(Course, course_id).status = "FAILED"
            job.result_summary_json = {**(job.result_summary_json or {}), "course_id": course_id, "lesson_id": lesson_id}
            session.commit()
