import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from Backend.core.config import Settings
from Backend.services.activity_service import course_activity
from Backend.services.llm_gateway import LLMGateway
from Backend.tests.test_llm_gateway import _settings, SampleConceptOutput
from Backend.tests.test_agent_tools import tool_env
from Backend.tests.test_scope_acceptance import app
from Database.models.all_models import AIRun, Course, ProcessingJob, GraphCheckpointRef, LessonVersion, ReviewResult


def test_cached_structured_result_restores_actual_provider():
    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"topic":"Caching","difficulty":2}'}}]})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        gateway = LLMGateway(settings=_settings(OPENROUTER_API_KEY="key"), http_client=client)
        gateway.generate_structured("system", "question", SampleConceptOutput)
        gateway.last_telemetry = {"provider": "different", "model": "different"}
        result = gateway.generate_structured("system", "question", SampleConceptOutput)
        assert result.topic == "Caching"
        assert gateway.last_telemetry["provider"] == "openrouter"
        assert gateway.last_telemetry["cached"] is True


def test_concurrent_gateway_calls_keep_their_own_telemetry():
    barrier = Barrier(2)
    def handler(request):
        if "googleapis" in str(request.url):
            return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "gemini"}]}}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "groq"}}]})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        gateway = LLMGateway(settings=_settings(GEMINI_API_KEY="g", GROQ_INFERENCE_TOKEN="q"), http_client=client)
        def call(provider):
            gateway.generate_text("sys", provider, provider_chain=[provider], use_cache=False)
            barrier.wait(timeout=5)
            return gateway.last_telemetry["provider"]
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(call, ["gemini", "groq"]))
        assert results == ["gemini", "groq"]


def test_cache_does_not_reuse_another_provider_route():
    def handler(request):
        content = "router" if "openrouter" in str(request.url) else "groq"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        gateway = LLMGateway(settings=_settings(OPENROUTER_API_KEY="router-test-key", GROQ_INFERENCE_TOKEN="groq-test-key"), http_client=client)
        first = gateway.generate_text("sys", "same question", provider_chain=["groq"])
        second = gateway.generate_text("sys", "same question", provider_chain=["openrouter"])
        assert first.provider == "groq" and second.provider == "openrouter"
        assert second.text == "router" and not second.cached


def test_activity_correlates_versions_reviews_and_redacts(tool_env):
    session = tool_env["session"]
    cid, uid = tool_env["course"].id, tool_env["owner"].id
    job = ProcessingJob(id=str(uuid4()), course_id=cid, user_id=uid, job_type="LESSON_WRITING", status="COMPLETED")
    session.add(job); session.flush()
    ref = GraphCheckpointRef(id=str(uuid4()), thread_id=str(uuid4()), course_id=cid, user_id=uid, job_id=job.id, graph_name="lesson_writer", status="COMPLETED")
    session.add(ref); session.flush()
    version = session.scalar(select(LessonVersion).where(LessonVersion.lesson_id == tool_env["lesson"].id))
    run = AIRun(id=str(uuid4()), course_id=cid, user_id=uid, job_id=job.id, checkpoint_ref_id=ref.id,
                lesson_version_id=version.id, agent_role="REVIEWER", node_name="review", provider="openrouter", model="test-model",
                prompt_version="review-v1", fallback_used=True, fallback_reason="secret-test-value",
                tool_calls_json=[{"tool":"read_sources", "status":"SUCCEEDED", "arguments":{"token":"secret-test-value"}, "result":"private source"}])
    session.add(run); session.flush()
    review = ReviewResult(course_id=cid, lesson_id=tool_env["lesson"].id, lesson_version_id=version.id,
                          target_type="LESSON", decision="NEEDS_REVIEW", passed=False, ai_run_id=run.id)
    session.add(review); session.flush()
    data = course_activity(session, cid, uid, _settings(OPENROUTER_API_KEY="secret-test-value"))
    assert data["status"] == "needs_review"
    assert data["runs"][0]["job_id"] == job.id
    assert data["runs"][0]["content_version"] == version.version_number
    assert data["checkpoints"][0]["id"] == ref.id
    assert data["reviews"][0]["run_id"] == run.id
    assert "secret-test-value" not in json.dumps(data)
    assert "private source" not in json.dumps(data)
    assert "arguments" not in data["runs"][0]["tools"][0]
    active_job = ProcessingJob(id=str(uuid4()), course_id=cid, user_id=uid, job_type="LESSON_WRITING", status="RUNNING")
    session.add(active_job)
    session.flush()
    assert course_activity(session, cid, uid, _settings())["status"] == "generating"


def test_activity_endpoint_owner_scope_and_restart_read(app):
    client, engine, storage, headers, course = app
    with Session(engine) as session:
        row = session.get(Course, course)
        session.add(AIRun(course_id=course, user_id=row.user_id, agent_role="TUTOR", provider="openrouter", model="verified-model"))
        session.commit()
    base = f"/api/v1/courses/{course}/activity"
    assert client.get(base).status_code == 401
    assert client.get(base, headers=headers[1]).status_code == 404
    assert client.get(base, headers=headers[0]).json()["runs"][0]["model"] == "verified-model"
    assert client.get(base, headers=headers[0]).json()["runs"][0]["model"] == "verified-model"


def test_provider_errors_do_not_log_credentials(caplog):
    def fail(*args):
        raise RuntimeError("Authorization: Bearer sk-secret-123456789 secret-test-value")
    gateway = LLMGateway(settings=_settings(OPENROUTER_API_KEY="secret-test-value"), chat_model_factory=fail)
    try:
        try:
            gateway.generate_text("sys", "question")
        except Exception as exc:
            assert "secret-test-value" not in str(exc)
        assert "secret-test-value" not in caplog.text
        assert "sk-secret-123456789" not in caplog.text
    finally:
        gateway.close()
