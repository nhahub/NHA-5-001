"""
Eduvance AI - Tutor RAG API Integration Tests
WBS 4.2 - Step 5: Integration Testing & Security Verification

Verifies:
- Authenticated POST /api/v1/courses/{course_id}/tutor/query
- Multi-tenant course isolation (404 on foreign course IDs and non-existent courses)
- Grounded query responses with Contract 4 compliance (citations, excerpts, confidence)
- Pedagogical abstention on out-of-scope queries (is_abstention=True, confidence <= 0.30)
- Telemetry event logging for TUTOR_QUERY interactions
- Validation error handling on malformed requests (422)

Owner: Member 2 (Content and RAG Engineer)
"""

from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from Backend.core.config import Settings
from Backend.main import create_app
from Database.models.all_models import (
    Base,
    ContentChunk,
    Course,
    Document,
    LearnerEvent,
)


@pytest.fixture
def tutor_test_env():
    """Sets up an in-memory SQLite test database with Alembic schema, users, and seed chunks."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    config = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")

    settings = Settings(_env_file=None, SECRET_KEY="test-only-tutor-signing-key-" * 3)

    with TestClient(create_app(engine, settings)) as client:
        # Register User 1 (Alice)
        alice_cred = {"email": "alice@example.com", "password": "valid-test-password"}
        reg_alice = client.post("/api/v1/auth/register", json={**alice_cred, "full_name": "Alice"})
        assert reg_alice.status_code == 201
        login_alice = client.post("/api/v1/auth/login", json=alice_cred)
        alice_token = login_alice.json()["access_token"]
        alice_headers = {"Authorization": f"Bearer {alice_token}"}
        alice_id = reg_alice.json()["id"]

        # Register User 2 (Bob)
        bob_cred = {"email": "bob@example.com", "password": "valid-test-password"}
        reg_bob = client.post("/api/v1/auth/register", json={**bob_cred, "full_name": "Bob"})
        assert reg_bob.status_code == 201
        login_bob = client.post("/api/v1/auth/login", json=bob_cred)
        bob_token = login_bob.json()["access_token"]
        bob_headers = {"Authorization": f"Bearer {bob_token}"}
        bob_id = reg_bob.json()["id"]

        # Alice creates a course
        res_course = client.post(
            "/api/v1/courses",
            headers=alice_headers,
            json={"title": "Python Data Structures", "domain": "Computer Science"},
        )
        assert res_course.status_code == 201
        alice_course_id = res_course.json()["id"]

        # Bob creates a course
        res_bob_course = client.post(
            "/api/v1/courses",
            headers=bob_headers,
            json={"title": "Organic Chemistry", "domain": "Science"},
        )
        assert res_bob_course.status_code == 201
        bob_course_id = res_bob_course.json()["id"]

        # Seed document and chunks for Alice's course directly into DB
        with Session(engine) as session:
            doc = Document(
                id=str(uuid4()),
                course_id=alice_course_id,
                filename="python_guide.pdf",
                file_path="mock/path.pdf",
                file_hash_sha256="0" * 64,
                page_count=3,
                file_size_bytes=4096,
                upload_status="EXTRACTED",
            )
            session.add(doc)
            session.flush()

            chunk1 = ContentChunk(
                id=str(uuid4()),
                document_id=doc.id,
                chunk_index=0,
                page_number=1,
                text_content=(
                    "In Python, a binary search tree is a node-based binary tree data structure where each node "
                    "has at most two children. The left subtree of a node contains only nodes with keys lesser than "
                    "the node's key, and the right subtree contains only nodes with keys greater than the node's key."
                ),
                token_count=52,
                metadata_json={"section_header": "Binary Search Trees"},
            )
            chunk2 = ContentChunk(
                id=str(uuid4()),
                document_id=doc.id,
                chunk_index=1,
                page_number=2,
                text_content=(
                    "Hash tables provide average O(1) time complexity for lookup, insertion, and deletion operations. "
                    "Hash collisions can be handled through chaining with linked lists or open addressing probing techniques."
                ),
                token_count=38,
                metadata_json={"section_header": "Hash Tables and Collisions"},
            )
            session.add_all([chunk1, chunk2])
            session.commit()

        yield {
            "client": client,
            "engine": engine,
            "alice_headers": alice_headers,
            "bob_headers": bob_headers,
            "alice_course_id": alice_course_id,
            "bob_course_id": bob_course_id,
            "alice_id": alice_id,
        }

    engine.dispose()


def test_tutor_requires_authentication(tutor_test_env):
    client = tutor_test_env["client"]
    course_id = tutor_test_env["alice_course_id"]

    # Without Authorization header
    resp_no_auth = client.post(
        f"/api/v1/courses/{course_id}/tutor/query",
        json={"query": "What is a binary search tree?"},
    )
    assert resp_no_auth.status_code == 401

    # With invalid Authorization token
    resp_invalid_auth = client.post(
        f"/api/v1/courses/{course_id}/tutor/query",
        headers={"Authorization": "Bearer invalid_jwt_token"},
        json={"query": "What is a binary search tree?"},
    )
    assert resp_invalid_auth.status_code == 401


def test_tutor_multi_tenant_isolation(tutor_test_env):
    client = tutor_test_env["client"]
    bob_headers = tutor_test_env["bob_headers"]
    alice_course_id = tutor_test_env["alice_course_id"]
    missing_course_id = str(uuid4())

    # Bob attempts to query Alice's course -> 404 Course not found
    resp_foreign = client.post(
        f"/api/v1/courses/{alice_course_id}/tutor/query",
        headers=bob_headers,
        json={"query": "What is a binary search tree?"},
    )
    assert resp_foreign.status_code == 404
    assert resp_foreign.json() == {"detail": "Course not found"}

    # Bob attempts to query non-existent course -> 404 Course not found
    resp_missing = client.post(
        f"/api/v1/courses/{missing_course_id}/tutor/query",
        headers=bob_headers,
        json={"query": "What is a binary search tree?"},
    )
    assert resp_missing.status_code == 404
    assert resp_missing.json() == {"detail": "Course not found"}


def test_tutor_grounded_query_success(tutor_test_env):
    client = tutor_test_env["client"]
    alice_headers = tutor_test_env["alice_headers"]
    alice_course_id = tutor_test_env["alice_course_id"]

    resp = client.post(
        f"/api/v1/courses/{alice_course_id}/tutor/query",
        headers=alice_headers,
        json={"query": "How do binary search trees organize keys?", "top_k": 2},
    )
    assert resp.status_code == 200
    assert resp.headers["cache-control"] == "no-store"

    data = resp.json()
    assert data["is_abstention"] is False
    assert data["abstention_reason"] is None
    assert 0.0 <= data["confidence_score"] <= 1.0
    assert data["confidence_score"] >= 0.35
    assert len(data["answer"]) >= 5
    assert "binary search tree" in data["answer"].casefold() or "keys" in data["answer"].casefold()

    # Verify Contract 4 citations structure
    assert len(data["citations"]) >= 1
    citation = data["citations"][0]
    assert citation["document_name"] == "python_guide.pdf"
    assert citation["page_number"] == 1
    assert "binary search tree" in citation["matched_text_excerpt"].casefold()
    from Database.models.all_models import AIRun
    with Session(tutor_test_env["engine"]) as session:
        run = session.scalar(select(AIRun).where(AIRun.course_id == alice_course_id, AIRun.agent_role == "TUTOR"))
        assert run is not None
        assert resp.headers["x-ai-run-id"] == run.id
        assert [call["tool"] for call in run.tool_calls_json] == ["search_course", "read_sources", "get_learning_progress"]
        assert run.usage_json["requested_top_k"] == 2


def test_tutor_out_of_scope_abstention(tutor_test_env):
    client = tutor_test_env["client"]
    alice_headers = tutor_test_env["alice_headers"]
    alice_course_id = tutor_test_env["alice_course_id"]

    # Question on thermodynamics asked in Python course
    resp = client.post(
        f"/api/v1/courses/{alice_course_id}/tutor/query",
        headers=alice_headers,
        json={"query": "What is the second law of thermodynamics?"},
    )
    assert resp.status_code == 200
    assert resp.headers["cache-control"] == "no-store"

    data = resp.json()
    assert data["is_abstention"] is True
    assert data["abstention_reason"] is not None
    assert data["confidence_score"] <= 0.30
    assert data["citations"] == []
    assert len(data["answer"]) >= 5
    assert "not covered" in data["answer"].casefold()


def test_tutor_telemetry_event_logged(tutor_test_env):
    client = tutor_test_env["client"]
    engine = tutor_test_env["engine"]
    alice_headers = tutor_test_env["alice_headers"]
    alice_course_id = tutor_test_env["alice_course_id"]
    alice_id = tutor_test_env["alice_id"]

    query_text = "What is the average time complexity of hash table lookups?"
    resp = client.post(
        f"/api/v1/courses/{alice_course_id}/tutor/query",
        headers=alice_headers,
        json={"query": query_text},
    )
    assert resp.status_code == 200

    # Verify telemetry event was recorded in DB
    with Session(engine) as session:
        events = session.scalars(
            select(LearnerEvent).where(
                LearnerEvent.course_id == alice_course_id,
                LearnerEvent.user_id == alice_id,
                LearnerEvent.event_type == "TUTOR_QUERY",
            )
        ).all()
        assert len(events) >= 1
        last_event = events[-1]
        assert last_event.payload.get("query") == query_text
        assert last_event.payload.get("is_abstention") is False


def test_tutor_validation_errors(tutor_test_env):
    client = tutor_test_env["client"]
    alice_headers = tutor_test_env["alice_headers"]
    alice_course_id = tutor_test_env["alice_course_id"]

    # Blank query
    resp_blank = client.post(
        f"/api/v1/courses/{alice_course_id}/tutor/query",
        headers=alice_headers,
        json={"query": "    "},
    )
    assert resp_blank.status_code == 422

    # Invalid top_k
    resp_bounds = client.post(
        f"/api/v1/courses/{alice_course_id}/tutor/query",
        headers=alice_headers,
        json={"query": "Valid query", "top_k": 50},
    )
    assert resp_bounds.status_code == 422


def test_tutor_router_wires_llm_gateway_when_enabled(monkeypatch, tutor_test_env):
    """Verifies tutor_router wires LLMGateway -> TutorEngine(llm_generator=...) cleanly."""
    from fastapi import FastAPI
    from Backend.auth import auth_dependencies
    from Backend.services.llm_gateway import LLMGateway
    from Backend.tutor import tutor_router
    from sqlalchemy.orm import sessionmaker

    captured_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_calls
        captured_calls += 1
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "Hash tables achieve O(1) average lookup time via key hashing [Page 2]."
                        }
                    }
                ]
            },
        )

    cfg = Settings(
        _env_file=None,
        SECRET_KEY="test-only-tutor-signing-key-" * 3,
        GROQ_INFERENCE_TOKEN="mock-groq-token",
    )
    gateway = LLMGateway(
        settings=cfg,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    deps = auth_dependencies(sessionmaker(bind=tutor_test_env["engine"]), cfg)
    isolated_app = FastAPI()
    isolated_app.include_router(
        tutor_router(deps, app_settings=cfg, llm_gateway=gateway),
        prefix=cfg.API_V1_STR,
    )

    with TestClient(isolated_app) as custom_client:
        res = custom_client.post(
            f"/api/v1/courses/{tutor_test_env['alice_course_id']}/tutor/query",
            headers=tutor_test_env["alice_headers"],
            json={"query": "What is the time complexity of hash table lookups?"},
        )
        assert res.status_code == 200
        body = res.json()
        assert captured_calls == 1
        assert body["is_abstention"] is False
        assert "O(1) average lookup time" in body["answer"]
        assert len(body["citations"]) >= 1

