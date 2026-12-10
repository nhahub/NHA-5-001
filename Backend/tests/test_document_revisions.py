"""Source limits, atomic failures, concurrent requests and immutable history."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4
import pytest
from fastapi.testclient import TestClient
from jose import jwt
from sqlalchemy import select
from sqlalchemy.orm import Session
from Backend.core.config import Settings
from Backend.main import create_app
from Backend.services.workflow_controller import WorkflowController
from Backend.tests.test_job_coordinator import env
from Backend.tests.test_scope_acceptance import pdf
from Database.models.all_models import (Course, Document, DocumentRevision, ContentChunk,
                                        Module, Lesson, ProcessingJob)


@pytest.fixture
def source_env(env):
    engine, storage, owner, stranger, ids = env
    settings = Settings(_env_file=None, SECRET_KEY="source-tests-" * 8,
                        MAX_PAGES_TOTAL=5, MAX_UPLOAD_SIZE_MB=1)
    def headers(uid):
        now = datetime.now(timezone.utc)
        token = jwt.encode({"sub": uid, "iat": now, "exp": now + timedelta(minutes=5),
            "iss": "eduvance", "aud": "eduvance-api", "token_type": "access"}, settings.SECRET_KEY, algorithm="HS256")
        return {"Authorization": f"Bearer {token}"}
    app = create_app(engine, settings, storage)
    # No generation is needed for these source mutation tests.
    with TestClient(app) as client:
        yield client, engine, storage, headers(owner), headers(stranger), ids


def upload(client, base, headers, pages=1, count=1):
    return client.post(base + "/documents", headers=headers,
                       files=[("files", (f"file-{i}.pdf", pdf(pages), "application/pdf")) for i in range(count)])


def test_separate_and_simultaneous_upload_limits(source_env):
    client, engine, storage, headers, _, ids = source_env
    base = f"/api/v1/courses/{ids[0]}"
    first = upload(client, base, headers)
    assert first.status_code == 201
    with ThreadPoolExecutor(max_workers=3) as pool:
        responses = list(pool.map(lambda _: upload(client, base, headers), range(3)))
    assert sorted(r.status_code for r in responses) == [201, 201, 400]
    budget = client.get(base + "/documents/summary", headers=headers).json()
    assert (budget["total_files"], budget["total_pages"]) == (3, 3)
    assert budget["can_remove"] and not budget["can_upload"]
    assert len(list(storage.get_upload_dir(ids[0]).glob("*.pdf"))) == 3
    assert upload(client, base, headers).status_code == 400
    assert upload(client, f"/api/v1/courses/{ids[1]}", headers, count=2).status_code == 201
    assert upload(client, f"/api/v1/courses/{ids[2]}", headers, count=3).status_code == 201


def test_page_size_and_invalid_batch_preserve_existing_upload(source_env):
    client, _, storage, headers, _, ids = source_env
    base = f"/api/v1/courses/{ids[0]}"
    identifier = upload(client, base, headers, pages=3).json()["document_ids"][0]
    original = client.get(base + f"/documents/{identifier}/download", headers=headers).content
    assert upload(client, base, headers, pages=3).status_code == 400
    assert client.post(base + "/documents", headers=headers, files=[
        ("files", ("valid.pdf", pdf(), "application/pdf")),
        ("files", ("corrupt.pdf", b"not a PDF", "application/pdf"))]).status_code == 400
    assert client.post(base + "/documents", headers=headers,
        files={"files": ("huge.pdf", b"x" * (1024 * 1024 + 1), "application/pdf")}).status_code == 413
    assert client.get(base + f"/documents/{identifier}/download", headers=headers).content == original
    assert len(list(storage.get_upload_dir(ids[0]).glob("*.pdf"))) == 1
    assert client.get(base + "/documents/summary", headers=headers).json()["total_pages"] == 3


def test_preprocessing_replacement_remove_and_owner_isolation(source_env):
    client, _, storage, headers, foreign, ids = source_env
    base = f"/api/v1/courses/{ids[0]}"
    identifier = upload(client, base, headers).json()["document_ids"][0]
    url = base + f"/documents/{identifier}"
    payload = {"file": ("replacement.pdf", pdf(2), "application/pdf")}
    assert client.put(url, headers=foreign, files=payload).status_code == 404
    assert client.delete(url, headers=foreign).status_code == 404
    assert client.get(url + "/versions", headers=foreign).status_code == 404
    assert client.put(f"/api/v1/courses/{ids[1]}/documents/{identifier}", headers=headers, files=payload).status_code == 404
    response = client.put(url, headers=headers, files=payload)
    assert response.status_code == 200
    assert response.json()["source_version"] == 2
    assert not response.json()["pending_reprocessing"]
    versions = client.get(url + "/versions", headers=headers).json()
    assert [v["state"] for v in versions] == ["ARCHIVED", "ACTIVE"]
    assert client.get(url + "/download?version=1", headers=headers).content == pdf()
    assert client.get(url + "/download", headers=headers).content == pdf(2)
    assert client.delete(url, headers=headers).json() == {"total_files": 0, "total_pages": 0}
    assert client.get(base, headers=headers).json()["status"] == "DRAFT"
    assert list(storage.get_upload_dir(ids[0]).glob("*.pdf")) == []


def test_partial_storage_and_commit_failures_leave_original_intact(source_env, monkeypatch):
    client, engine, storage, headers, _, ids = source_env
    base = f"/api/v1/courses/{ids[0]}"
    identifier = upload(client, base, headers).json()["document_ids"][0]
    original_paths = set(storage.get_upload_dir(ids[0]).glob("*.pdf"))
    async def fail_after_write(course_id, filename, content):
        (storage.get_upload_dir(course_id) / filename).write_bytes(b"partial")
        raise OSError("injected disk failure")
    with monkeypatch.context() as patch:
        patch.setattr(storage, "save_upload", fail_after_write)
        with pytest.raises(OSError):
            upload(client, base, headers)
    def fail_commit(self):
        raise RuntimeError("injected commit failure")
    with monkeypatch.context() as patch:
        patch.setattr(Session, "commit", fail_commit)
        with pytest.raises(RuntimeError):
            client.put(base + f"/documents/{identifier}", headers=headers,
                       files={"file": ("new.pdf", pdf(2), "application/pdf")})
    assert set(storage.get_upload_dir(ids[0]).glob("*.pdf")) == original_paths
    with Session(engine) as session:
        assert session.get(Document, identifier).page_count == 1
        assert session.scalars(select(DocumentRevision)).all() == []


def test_post_generation_revision_keeps_citations_and_records_affected_lessons(source_env):
    client, engine, storage, headers, foreign, ids = source_env
    base = f"/api/v1/courses/{ids[0]}"
    identifier = upload(client, base, headers).json()["document_ids"][0]
    with Session(engine) as session:
        session.get(Course, ids[0]).status = "APPROVED"
        chunk = ContentChunk(document_id=identifier, chunk_index=0, page_number=1, text_content="Existing citation", token_count=2)
        module = Module(course_id=ids[0], title="Module", sequence_order=1)
        session.add_all([chunk, module]); session.flush()
        lesson = Lesson(module_id=module.id, title="Affected lesson", sequence_order=1, source_chunk_ids=[chunk.id])
        session.add(lesson); session.commit()
        lesson_id, chunk_id = lesson.id, chunk.id
    url = base + f"/documents/{identifier}"
    response = client.put(url, headers=headers, files={"file": ("updated.pdf", pdf(3), "application/pdf")})
    assert response.json()["pending_reprocessing"] is True
    meta = client.get(base + "/documents", headers=headers).json()[0]
    assert meta["pending_version"] == 2 and meta["source_version"] == 1
    assert meta["affected_lesson_ids"] == [lesson_id]
    assert client.get(url + "/download", headers=headers).content == pdf()
    assert client.get(url + "/download?version=2", headers=headers).content == pdf(3)
    assert client.get(url + "/download?version=2", headers=foreign).status_code == 404
    assert client.delete(url, headers=headers).status_code == 409
    budget = client.get(base + "/documents/summary", headers=headers).json()
    assert budget["total_pages"] == 1 and budget["proposed_total_pages"] == 3
    with Session(engine) as session:
        assert session.get(ContentChunk, chunk_id).text_content == "Existing citation"
        assert session.get(Lesson, lesson_id).source_chunk_ids == [chunk_id]
        assert session.get(Course, ids[0]).status == "APPROVED"
    assert client.put(url, headers=headers, files={"file": ("latest.pdf", pdf(2), "application/pdf")}).json()["source_version"] == 3
    assert [r["state"] for r in client.get(url + "/versions", headers=headers).json()] == ["ACTIVE", "SUPERSEDED", "PENDING"]


def test_active_processing_blocks_source_mutations(source_env):
    client, engine, _, headers, _, ids = source_env
    base = f"/api/v1/courses/{ids[0]}"
    identifier = upload(client, base, headers).json()["document_ids"][0]
    client.app.state.jobs.close()
    with Session(engine) as session:
        course = session.get(Course, ids[0])
        session.add(ProcessingJob(course_id=course.id, user_id=course.user_id, job_type="CONTENT", status="RUNNING"))
        session.commit()
    assert upload(client, base, headers).status_code == 409
    assert client.delete(base + f"/documents/{identifier}", headers=headers).status_code == 409
    assert client.put(base + f"/documents/{identifier}", headers=headers,
                      files={"file": ("new.pdf", pdf(), "application/pdf")}).status_code == 409


def test_hard_budget_config_cannot_be_expanded():
    for kwargs in ({"MAX_DOCUMENTS_PER_COURSE": 4}, {"MAX_PAGES_TOTAL": 51}, {"MAX_UPLOAD_SIZE_MB": 0}):
        with pytest.raises(ValueError):
            Settings(_env_file=None, **kwargs)


def test_replacement_budget_is_atomic_across_documents(source_env):
    client, _, _, headers, _, ids = source_env
    base = f"/api/v1/courses/{ids[0]}"
    documents = upload(client, base, headers, count=2).json()["document_ids"]
    def replace(identifier):
        return client.put(base + f"/documents/{identifier}", headers=headers,
                          files={"file": ("larger.pdf", pdf(3), "application/pdf")})
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(replace, documents))
    assert sorted(result.status_code for result in results) == [200, 400]
    assert client.get(base + "/documents/summary", headers=headers).json()["total_pages"] == 4


def test_configured_limit_applies_to_upload_and_worker(source_env):
    client, engine, storage, headers, _, ids = source_env
    base = f"/api/v1/courses/{ids[0]}"
    assert upload(client, base, headers, count=3).status_code == 201
    config = Settings(_env_file=None, SECRET_KEY="source-tests-" * 8,
                      MAX_DOCUMENTS_PER_COURSE=2, MAX_PAGES_TOTAL=2)
    # A stricter deployment must reject old oversized inputs at execution too.
    with Session(engine) as session:
        WorkflowController(config).run_content(session, ids[0], storage)
        assert session.get(Course, ids[0]).status == "FAILED"
    with TestClient(create_app(engine, config, storage)) as limited:
        base = f"/api/v1/courses/{ids[1]}"
        assert upload(limited, base, headers, count=3).status_code == 400
        assert upload(limited, base, headers, count=2).status_code == 201
        budget = limited.get(base + "/documents/summary", headers=headers).json()
        assert budget["max_files"] == 2 and budget["max_pages"] == 2
