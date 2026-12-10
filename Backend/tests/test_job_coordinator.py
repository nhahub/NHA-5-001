"""Real file-backed job scheduling, crash recovery, cancellation and ownership."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import threading
import time
from uuid import uuid4

from fastapi.testclient import TestClient
from jose import jwt
import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from Backend.core.config import Settings
from Backend.main import create_app
from Backend.services.job_coordinator import JobCoordinator, enqueue, cancel_job
from Backend.services.storage_service import StorageService
from Backend.services.workflow_controller import WorkflowController
from Database.models.all_models import Base, Course, ProcessingJob, User, WorkflowTask


@pytest.fixture
def env(tmp_path):
    engine = create_engine(f"sqlite:///{(tmp_path / 'jobs.db').as_posix()}",
                           connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    owner, stranger = str(uuid4()), str(uuid4())
    ids = [str(uuid4()) for _ in range(4)]
    with Session(engine) as session:
        session.add_all([User(id=uid, email=f"{uid}@example.invalid", password_hash="unused", full_name="Test")
                         for uid in (owner, stranger)])
        session.flush()
        session.add_all([Course(id=cid, user_id=owner, title="Test", domain="General", status="UPLOADED")
                         for cid in ids])
        session.commit()
    storage = StorageService(str(tmp_path / "storage"))
    yield engine, storage, owner, stranger, ids
    engine.dispose()


def wait_until(predicate):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("Timed out waiting for worker state")


def state(engine, job_id):
    with Session(engine) as session:
        return session.get(ProcessingJob, job_id).status


def test_concurrent_duplicates_are_one_durable_job(env):
    engine, _, owner, _, ids = env
    def submit(_):
        with Session(engine) as session:
            return enqueue(session, ids[0], owner, "CONTENT", key="same-request").id
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = list(pool.map(submit, range(12)))
    assert len(set(jobs)) == 1
    with Session(engine) as session:
        job = session.get(ProcessingJob, jobs[0])
        job.status = "COMPLETED"
        session.commit()
        assert enqueue(session, ids[0], owner, "CONTENT", key="same-request").id == job.id
        with pytest.raises(ValueError, match="different request"):
            enqueue(session, ids[0], owner, "VIDEO_GEN", key="same-request")


def test_two_dispatchers_bound_workers_and_isolate_failure(env, monkeypatch):
    engine, storage, owner, _, ids = env
    release = threading.Event()
    guard = threading.Lock()
    running, maximum, started = 0, 0, []
    def content(self, session, course_id, storage, checkpoint=None):
        nonlocal running, maximum
        with guard:
            running += 1
            maximum = max(maximum, running)
            started.append(str(course_id))
        try:
            assert release.wait(8)
            if str(course_id) == ids[0]:
                raise RuntimeError("injected failure")
            session.get(Course, str(course_id)).status = "APPROVED"
            session.commit()
        finally:
            with guard:
                running -= 1
    monkeypatch.setattr(WorkflowController, "run_content", content)
    with Session(engine) as session:
        jobs = [enqueue(session, cid, owner, "CONTENT").id for cid in ids]
    a, b = JobCoordinator(engine, storage), JobCoordinator(engine, storage)
    a.start(); b.start()
    try:
        wait_until(lambda: len(started) == 2)
        assert sum(state(engine, jid) == "QUEUED" for jid in jobs) == 2
        release.set()
        wait_until(lambda: all(state(engine, jid) in ("FAILED", "COMPLETED") for jid in jobs))
        assert maximum == 2
        assert len(started) == len(set(started)) == 4
        assert state(engine, jobs[0]) == "FAILED"
        assert all(state(engine, jid) == "COMPLETED" for jid in jobs[1:])
    finally:
        release.set(); a.close(); b.close()


def test_restart_resumes_interrupted_job_and_preserves_completed_stage(env, monkeypatch):
    engine, storage, owner, _, ids = env
    with Session(engine) as session:
        job = enqueue(session, ids[0], owner, "CONTENT")
        job_id = job.id
        job.status = "RUNNING"
        session.add_all([WorkflowTask(course_id=ids[0], task_type="EXTRACTION", status="COMPLETED"),
                         WorkflowTask(course_id=ids[0], task_type="COURSE_DESIGN", status="RUNNING")])
        session.commit()
    def resume(self, session, course_id, storage, checkpoint=None):
        assert session.scalar(select(WorkflowTask).where(WorkflowTask.task_type == "EXTRACTION")).status == "COMPLETED"
        assert session.scalar(select(WorkflowTask).where(WorkflowTask.task_type == "COURSE_DESIGN")).status == "FAILED"
        session.get(Course, str(course_id)).status = "APPROVED"
        session.commit()
    monkeypatch.setattr(WorkflowController, "run_content", resume)
    coordinator = JobCoordinator(engine, storage)
    coordinator.start()
    try:
        wait_until(lambda: state(engine, job_id) == "COMPLETED")
    finally:
        coordinator.close()


def test_queued_cancel_does_not_execute_and_releases_course(env, monkeypatch):
    engine, storage, owner, _, ids = env
    def forbidden(*args, **kwargs):
        pytest.fail("Cancelled queued work must never execute")
    monkeypatch.setattr(WorkflowController, "run_content", forbidden)
    with Session(engine) as session:
        job = enqueue(session, ids[0], owner, "CONTENT")
        job_id = job.id
        cancel_job(session, job)
    coordinator = JobCoordinator(engine, storage)
    coordinator.start()
    try:
        wait_until(lambda: state(engine, job_id) == "CANCELLED")
    finally:
        coordinator.close()
    with Session(engine) as session:
        assert enqueue(session, ids[0], owner, "CONTENT").id != job_id


def test_http_returns_before_completion_and_cancel_is_owner_scoped(env, monkeypatch):
    engine, storage, owner, stranger, ids = env
    entered, release = threading.Event(), threading.Event()
    def content(self, session, course_id, storage, checkpoint=None):
        entered.set()
        assert release.wait(8)
        checkpoint("NEXT_STAGE")
        pytest.fail("Cancelled work must stop at next boundary")
    monkeypatch.setattr(WorkflowController, "run_content", content)
    settings = Settings(_env_file=None, SECRET_KEY="job-test-signing-key-" * 4)
    def headers(uid):
        now = datetime.now(timezone.utc)
        token = jwt.encode({"sub": uid, "iat": now, "exp": now + timedelta(minutes=5),
            "iss": "eduvance", "aud": "eduvance-api", "token_type": "access"}, settings.SECRET_KEY, algorithm="HS256")
        return {"Authorization": f"Bearer {token}"}
    with TestClient(create_app(engine, settings, storage)) as client:
        try:
            base = f"/api/v1/courses/{ids[0]}"
            response = client.post(base + "/process", headers=headers(owner))
            assert response.status_code == 202
            assert not release.is_set()
            assert entered.wait(3)
            job_id = response.json()["job_id"]
            repeated = client.post(base + "/process", headers=headers(owner))
            assert repeated.json()["job_id"] == job_id
            url = base + f"/jobs/{job_id}"
            assert client.get(url).status_code == 401
            assert client.get(url, headers=headers(stranger)).status_code == 404
            assert client.post(url + "/cancel", headers=headers(stranger)).status_code == 404
            assert client.get(f"/api/v1/courses/{ids[1]}/jobs/{job_id}", headers=headers(owner)).status_code == 404
            assert client.post(url + "/cancel", headers=headers(owner)).json()["cancel_requested"]
            release.set()
            wait_until(lambda: client.get(url, headers=headers(owner)).json()["status"] == "CANCELLED")
        finally:
            release.set()
