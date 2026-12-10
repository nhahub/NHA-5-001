"""Step 3 validation: Selective Vision OCR, AI text refinement, sqlite-vec embeddings, and hybrid Tutor RAG."""
from __future__ import annotations

import json
import math
from uuid import UUID, uuid4

import httpx
import pytest
from alembic import command
from alembic.config import Config
from pathlib import Path
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from AI_Modules.Extraction.chunker import DocumentChunker
from AI_Modules.Extraction.ocr_runner import OCRRunner
from AI_Modules.Extraction.persistence import ExtractionPersistenceService
from AI_Modules.Extraction.pipeline import ContentExtractionPipeline
from AI_Modules.Extraction.schemas import ExtractedPage
from AI_Modules.Extraction.text_extractor import TextExtractor
from AI_Modules.Extraction.vision_ocr import classify_vision_need
from AI_Modules.Tutor_RAG.retriever import CourseRetriever
from AI_Modules.Tutor_RAG.schemas import TutorQueryRequest
from AI_Modules.Tutor_RAG.tutor_engine import TutorEngine
from AI_Modules.Tutor_RAG.vector_store import CourseVectorStore, EMBEDDING_DIM
from Backend.core.config import Settings
from Backend.services.llm_gateway import LLMGateway
from Backend.services.tutor_graph import TutorGraph
from Backend.tests.fixtures.v2_baseline_fixtures import (
    make_mixed_pdf,
    make_native_pdf,
    make_scanned_pdf,
)
from Database.models.all_models import (
    ChunkEmbedding,
    ContentChunk,
    Course,
    Document,
    DocumentPage,
    User,
)


def _migrated_session():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    cfg = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    with engine.begin() as conn:
        cfg.attributes["connection"] = conn
        command.upgrade(cfg, "head")
    return engine


def _settings(**kwargs) -> Settings:
    defaults = {
        "_env_file": None,
        "GEMINI_API_KEY": "gem-test",
        "OPENROUTER_API_KEY": "or-test",
        "GROQ_INFERENCE_TOKEN": "groq-test",
        "MISTRAL_API_KEY": "",
        "OLLAMA_BASE_URL": "",
        "LLM_ENABLED": True,
        "LLM_INFERENCE_POLICY": "cloud_only",
    }
    defaults.update(kwargs)
    return Settings(**defaults)


def _orthogonal_embedding(text: str, dim: int = 768) -> list[float]:
    """Deterministic unit-vector embedding placing distinct semantic topics on distinct axes."""
    low = text.casefold()
    vec = [0.0] * dim
    # Topic axis 0: Consensus / Fault tolerance (also shared synonyms)
    if any(k in low for k in ("consensus", "raft", "byzantine", "malicious", "replicated", "leader", "fault")):
        vec[0] += 1.0
    # Topic axis 1: Gradient descent / Calculus optimization
    if any(k in low for k in ("gradient", "loss", "derivative", "descent", "optimization", "convergence", "theorem")):
        vec[1] += 1.0
    # Topic axis 2: Python recursion / Code
    if any(k in low for k in ("def ", "recursion", "base_case", "factorial", "python", "function")):
        vec[2] += 1.0
    # Topic axis 3: Unrelated cooking / baking
    if any(k in low for k in ("chocolate", "cake", "bake", "oven", "flour")):
        vec[3] += 1.0
    if not any(vec):
        vec[4] = 1.0
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec]


def test_selective_vision_ocr_skips_ordinary_pages_and_verifies_complex_pages():
    # Ordinary native prose page -> Vision NOT triggered
    assert classify_vision_need(
        "Consensus algorithms allow distributed nodes to agree on shared state across network partitions and restarts reliably.",
        "",
        has_images=False,
        confidence=None,
        needs_review=False,
        flags={},
    ) is None

    # Decorative image slide with substantial normal English prose -> Vision NOT triggered unnecessarily
    assert classify_vision_need(
        "Cloud-native architectures decouple services behind load balancers so stateless API workers can scale horizontally across regions without shared memory contention during peak user demand.",
        "",
        has_images=True,
        confidence=None,
        needs_review=False,
        flags={},
    ) is None

    # Low confidence OCR, equations, code, and diagrams DO trigger selectively
    assert classify_vision_need("", "noisy text", has_images=True, confidence=0.45, needs_review=True, flags={"low_ocr_confidence": True}) == "low_confidence_ocr"
    assert classify_vision_need("Compute \u2211 x_i over \u03b8", "", has_images=True, confidence=None, needs_review=False, flags={"mathematical_notation": True}) == "math_equations"
    assert classify_vision_need("def factorial(n):\n    return 1 if n <= 1 else n * factorial(n - 1)", "", has_images=True, confidence=None, needs_review=False, flags={}) == "programming_code"
    assert classify_vision_need("def factorial(n):\n    return 1 if n <= 1 else n * factorial(n - 1)", "", has_images=False, confidence=None, needs_review=False, flags={}) is None
    assert classify_vision_need("Figure 1: Microservices architecture diagram.", "", has_images=True, confidence=None, needs_review=False, flags={}) == "table_or_diagram"


def test_vision_ocr_failover_and_selective_pipeline_invocation(monkeypatch):
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append(url)
        if "generativelanguage.googleapis.com" in url:
            return httpx.Response(429, json={"error": "rate_limited"})
        if "openrouter.ai" in url:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    "Gradient Descent Update Rule\n\n"
                                    "$$\n\\theta_{t+1} = \\theta_t - \\eta \\nabla_{\\theta} J(\\theta_t)\n$$\n\n"
                                    "```python\ndef step(theta, grad, lr=0.01):\n    return theta - lr * grad\n```"
                                )
                            }
                        }
                    ]
                },
            )
        raise AssertionError(f"Unexpected URL: {url}")

    gw = LLMGateway(settings=_settings(), http_client=httpx.Client(transport=httpx.MockTransport(handler)))

    class LowConfOCR:
        def recognize(self, pdf_bytes, page_index):
            return {"text": "noisy garbled eq", "confidence": 0.42, "boxes": [], "engine": "rapidocr", "version": "3.10", "blank": False}

    pdf_bytes = make_mixed_pdf(
        [
            "Ordinary Native Text Page.",
            "Distributed consensus ensures fault tolerance across multiple state machine replicas.",
            "All nodes agree on sequential log entries before committing storage transactions.",
        ],
        ["Scanned page with equation and python snippet"],
    )
    extractor = TextExtractor(ocr_runner=LowConfOCR(), llm_gateway=gw)
    pages = extractor.extract_pages(pdf_bytes)

    assert len(pages) == 2
    # Page 1: ordinary native text page did NOT invoke Vision
    assert not pages[0].quality_flags.get("vision_verified")
    # Page 2: low-confidence scanned page DID invoke Vision (failing over Gemini -> OpenRouter)
    assert pages[1].page_number == 2
    assert pages[1].quality_flags.get("vision_verified") is True
    assert pages[1].quality_flags.get("vision_provider") == "openrouter"
    assert pages[1].needs_review is False
    assert "$$" in pages[1].text
    assert "```python" in pages[1].text
    assert len(calls) == 2


def test_ai_refinement_removes_noise_preserves_math_code_and_raw_text():
    raw_page_1 = (
        "CS 401 Distributed Systems - Prof. Jane Doe - Oct 14, 2025\n"
        "Page 1 of 2\n"
        "1.1 Gradient Optimization\n"
        "Definition: Gradient descent iteratively minimizes empirical risk L(w) = (1/n) sum (y_i - w^T x_i)^2.\n"
        "def gd_step(w, grad, lr):\n"
        "    return w - lr * grad\n"
        "University Lecture Notes"
    )
    raw_page_2 = (
        "CS 401 Distributed Systems - Prof. Jane Doe - Oct 14, 2025\n"
        "Page 2 of 2\n"
        "1.2 Convergence Condition\n"
        "For convex L-smooth objectives, choosing learning rate eta <= 1/L guarantees monotonic loss reduction.\n"
        "University Lecture Notes"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompt = body["contents"][0]["parts"][0]["text"]
        if "Page 1" in prompt:
            cleaned = (
                "## 1.1 Gradient Optimization\n\n"
                "Definition: Gradient descent iteratively minimizes empirical risk "
                "$$L(w) = \\frac{1}{n} \\sum_{i=1}^{n} (y_i - w^T x_i)^2$$.\n\n"
                "```python\ndef gd_step(w, grad, lr):\n    return w - lr * grad\n```"
            )
        else:
            cleaned = (
                "## 1.2 Convergence Condition\n\n"
                "For convex $L$-smooth objectives, choosing learning rate $\\eta \\le \\frac{1}{L}$ "
                "guarantees monotonic loss reduction."
            )
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": cleaned}]}}]})

    gw = LLMGateway(settings=_settings(), http_client=httpx.Client(transport=httpx.MockTransport(handler)))

    engine = _migrated_session()
    try:
        with Session(engine) as session:
            user = User(id=str(uuid4()), email="refiner@example.invalid", password_hash="h", full_name="Refiner")
            session.add(user)
            session.flush()
            course = Course(id=str(uuid4()), user_id=user.id, title="Optimization", domain="ML", status="UPLOADED")
            session.add(course)
            session.flush()
            pdf_bytes = make_native_pdf([raw_page_1.splitlines(), raw_page_2.splitlines()])
            doc = Document(
                id=str(uuid4()),
                course_id=course.id,
                filename="notes.pdf",
                file_path="notes.pdf",
                file_hash_sha256="b" * 64,
                page_count=2,
                file_size_bytes=len(pdf_bytes),
            )
            session.add(doc)
            session.commit()

            pipeline = ContentExtractionPipeline(extractor=TextExtractor(llm_gateway=gw))
            out = pipeline.process_course_documents(UUID(course.id), [(UUID(doc.id), pdf_bytes)], session=session, persist=True)

            # Persistence stores raw extracted_text separately from AI refined_text
            db_pages = session.scalars(select(DocumentPage).where(DocumentPage.document_id == doc.id).order_by(DocumentPage.page_number)).all()
            assert len(db_pages) == 2
            assert "Prof. Jane Doe" in db_pages[0].extracted_text  # Raw unchanged!
            assert "Prof. Jane Doe" not in (db_pages[0].refined_text or "")
            assert "$$L(w)" in (db_pages[0].refined_text or "")
            assert "```python" in (db_pages[0].refined_text or "")
            assert len(out.chunks) >= 2
            # Chunks keep fenced code block unbroken & carry cleaned math
            p1_chunks = [c for c in out.chunks if c.page_number == 1]
            assert any("```python" in c.text_content and "def gd_step" in c.text_content and c.text_content.count("```") == 2 for c in p1_chunks)
    finally:
        engine.dispose()


def test_chunker_preserves_fenced_code_and_math_blocks():
    page = ExtractedPage(
        page_number=1,
        text="raw",
        refined_text=(
            "## Dynamic Programming\n\n"
            + ("Background prose explaining memoization structure and state transitions. " * 40)
            + "\n\n```python\n"
            + "\n".join(f"def helper_{i}(x):\n    return x + {i}\n" for i in range(6))
            + "\n```\n\n"
            + "$$\nf(n) = f(n-1) + f(n-2)\n\n"
            + "\\text{with } f(0) = 0, f(1) = 1\n$$"
        ),
        char_count=500,
        word_count=90,
    )
    chunks = DocumentChunker(chunk_size_tokens=120, chunk_overlap_tokens=20).chunk_pages([page], uuid4())
    assert len(chunks) >= 2
    code_chunks = [c for c in chunks if "def helper_0" in c.text_content]
    assert code_chunks and code_chunks[0].text_content.count("```") == 2
    math_chunks = [c for c in chunks if "f(n) = f(n-1)" in c.text_content]
    assert math_chunks and math_chunks[0].text_content.count("$$") == 2


def test_embeddings_failover_vector_storage_course_isolation_and_hybrid_rag():
    embed_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        embed_calls.append(url)
        if "generativelanguage.googleapis.com" in url and "batchEmbedContents" in url:
            body = json.loads(request.content.decode("utf-8"))
            reqs = body["requests"]
            return httpx.Response(
                200,
                json={"embeddings": [{"values": _orthogonal_embedding(r["content"]["parts"][0]["text"])} for r in reqs]},
            )
        if "generativelanguage.googleapis.com" in url:
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "Yes, replicated state machines tolerate malicious failures [Page 1]."}]}}]},
            )
        raise AssertionError(f"Unexpected URL: {url}")

    gw = LLMGateway(settings=_settings(), http_client=httpx.Client(transport=httpx.MockTransport(handler)))

    # 1. Verify failover Gemini 429 -> OpenRouter free embeddings
    failover_calls = []

    def failover_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        failover_calls.append(url)
        if "generativelanguage.googleapis.com" in url:
            return httpx.Response(429, json={"error": "rate_limit"})
        if "openrouter.ai/api/v1/embeddings" in url:
            body = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={"data": [{"index": i, "embedding": _orthogonal_embedding(t)} for i, t in enumerate(body["input"])]},
            )
        raise AssertionError(f"Unexpected URL: {url}")

    gw_failover = LLMGateway(settings=_settings(), http_client=httpx.Client(transport=httpx.MockTransport(failover_handler)))
    fb_res = gw_failover.generate_embeddings(["Raft consensus protocol"], dimensions=EMBEDDING_DIM)
    assert fb_res.provider == "openrouter"
    assert fb_res.fallback_used is True
    assert len(fb_res.vectors[0]) == EMBEDDING_DIM

    # 2. Vector storage + course isolation + Hybrid RAG (paraphrased semantic query + out-of-scope abstention)
    engine = _migrated_session()
    try:
        with Session(engine) as session:
            u1 = User(id=str(uuid4()), email="u1@example.invalid", password_hash="h", full_name="User 1")
            u2 = User(id=str(uuid4()), email="u2@example.invalid", password_hash="h", full_name="User 2")
            session.add_all([u1, u2])
            session.flush()

            c1 = Course(id=str(uuid4()), user_id=u1.id, title="Distributed Systems", domain="CS", status="APPROVED")
            c2 = Course(id=str(uuid4()), user_id=u2.id, title="Culinary Arts", domain="Cooking", status="APPROVED")
            session.add_all([c1, c2])
            session.flush()

            d1 = Document(id=str(uuid4()), course_id=c1.id, filename="dist.pdf", file_path="dist.pdf", file_hash_sha256="1" * 64, page_count=2, file_size_bytes=200)
            d2 = Document(id=str(uuid4()), course_id=c2.id, filename="cook.pdf", file_path="cook.pdf", file_hash_sha256="2" * 64, page_count=1, file_size_bytes=100)
            session.add_all([d1, d2])
            session.flush()

            ch1 = ContentChunk(
                id=str(uuid4()), document_id=d1.id, chunk_index=0, page_number=1,
                text_content="Replicated state machines tolerate Byzantine server attacks through quorum voting.",
                token_count=14, metadata_json={"section_header": "Fault Tolerance"},
            )
            ch2 = ContentChunk(
                id=str(uuid4()), document_id=d1.id, chunk_index=1, page_number=2,
                text_content="Gradient optimization adjusts weights incrementally to minimize empirical error.",
                token_count=12, metadata_json={"section_header": "Optimization"},
            )
            ch_other = ContentChunk(
                id=str(uuid4()), document_id=d2.id, chunk_index=0, page_number=1,
                text_content="Chocolate cake baking requires preheating the oven and sifting cocoa flour.",
                token_count=14, metadata_json={"section_header": "Baking"},
            )
            session.add_all([ch1, ch2, ch_other])
            session.commit()

            store = CourseVectorStore()
            assert store.index_course_chunks(session, c1.id, [ch1, ch2], llm_gateway=gw, commit=True) == 2
            assert store.index_course_chunks(session, c2.id, [ch_other], llm_gateway=gw, commit=True) == 1
            assert ch1.embedding_id is not None
            assert session.scalar(select(ChunkEmbedding).where(ChunkEmbedding.chunk_id == ch1.id)) is not None

            # Semantic paraphrase with ZERO exact stem overlap against ch1 ("consensus protocol malicious node"):
            retriever = CourseRetriever(llm_gateway=gw, vector_store=store)
            hits = retriever.retrieve_chunks(session, UUID(c1.id), "Explain Raft leader behavior")
            assert hits and hits[0].chunk_id == UUID(ch1.id)
            assert hits[0].page_number == 1
            assert hits[0].semantic_score >= 0.9

            # TutorGraph uses semantic retrieval & cites page 1, and abstains on Course 2 baking topic!
            tutor = TutorEngine(retriever=retriever, llm_gateway=gw)
            in_scope = TutorGraph(session, c1.id, u1.id, tutor).run(TutorQueryRequest(query="Explain Raft leader behavior"))
            assert not in_scope.is_abstention
            assert in_scope.citations and in_scope.citations[0].page_number == 1

            out_of_scope = TutorGraph(session, c1.id, u1.id, tutor).run(
                TutorQueryRequest(query="How do you bake a chocolate cake in an oven?")
            )
            assert out_of_scope.is_abstention is True
            assert out_of_scope.citations == []
    finally:
        engine.dispose()


def test_never_mixes_embedding_models_and_handles_failover_model_switch():
    """Verifies re-indexing under failover aligns the whole course space and query fails safe."""
    mode = {"fail_gemini": False}
    query_models_seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "generativelanguage.googleapis.com" in url and "batchEmbedContents" in url:
            if mode["fail_gemini"]:
                return httpx.Response(429, json={"error": "quota_exhausted"})
            body = json.loads(request.content.decode("utf-8"))
            query_models_seen.append("gemini-embedding-001")
            return httpx.Response(
                200,
                json={"embeddings": [{"values": _orthogonal_embedding(r["content"]["parts"][0]["text"])} for r in body["requests"]]},
            )
        if "openrouter.ai/api/v1/embeddings" in url:
            body = json.loads(request.content.decode("utf-8"))
            query_models_seen.append(str(body.get("model")))
            return httpx.Response(
                200,
                json={"data": [{"index": i, "embedding": _orthogonal_embedding(t)} for i, t in enumerate(body["input"])]},
            )
        raise AssertionError(f"Unexpected URL: {url}")

    gw = LLMGateway(settings=_settings(), http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    engine = _migrated_session()
    try:
        with Session(engine) as session:
            u = User(id=str(uuid4()), email="vec@example.invalid", password_hash="h", full_name="Vec Guard")
            session.add(u)
            session.flush()
            c = Course(id=str(uuid4()), user_id=u.id, title="Distributed Systems", domain="CS", status="APPROVED")
            session.add(c)
            session.flush()
            d = Document(id=str(uuid4()), course_id=c.id, filename="doc.pdf", file_path="doc.pdf", file_hash_sha256="3" * 64, page_count=2, file_size_bytes=200)
            session.add(d)
            session.flush()
            ch1 = ContentChunk(
                id=str(uuid4()), document_id=d.id, chunk_index=0, page_number=1,
                text_content="Replicated logs guarantee consensus across fault domains.", token_count=10,
            )
            ch2 = ContentChunk(
                id=str(uuid4()), document_id=d.id, chunk_index=1, page_number=2,
                text_content="Gradient descent minimizes empirical optimization error.", token_count=8,
            )
            session.add_all([ch1, ch2])
            session.commit()

            store = CourseVectorStore()
            # 1. Initial index of chunk 1 uses Gemini
            assert store.index_course_chunks(session, c.id, [ch1], llm_gateway=gw, commit=True) == 1
            assert store.get_course_index_metadata(session, c.id) == ("gemini", "gemini-embedding-001", EMBEDDING_DIM)

            # 2. If Gemini fails during query, NEVER mix OpenRouter query vector against Gemini stored vectors
            mode["fail_gemini"] = True
            retriever = CourseRetriever(llm_gateway=gw, vector_store=store)
            fallback_hits = retriever.retrieve_chunks(session, UUID(c.id), "consensus logs")
            assert fallback_hits and fallback_hits[0].semantic_score == 0.0
            assert "nvidia/nemotron-3.5-embed-1b:free" not in query_models_seen

            # 3. Indexing chunk 2 while Gemini fails triggers failover to OpenRouter & aligns ch1 + ch2 into the new space
            assert store.index_course_chunks(session, c.id, [ch2], llm_gateway=gw, commit=True) >= 1
            spaces = session.execute(
                select(ChunkEmbedding.embedding_provider, ChunkEmbedding.embedding_model, ChunkEmbedding.dimensions)
                .where(ChunkEmbedding.course_id == c.id)
                .distinct()
            ).all()
            assert len(spaces) == 1
            assert spaces[0] == ("openrouter", "nvidia/nemotron-3.5-embed-1b:free", EMBEDDING_DIM)
            assert store.get_course_index_metadata(session, c.id) == ("openrouter", "nvidia/nemotron-3.5-embed-1b:free", EMBEDDING_DIM)

            # 4. Query now uses matching OpenRouter embedding model cleanly
            hits = retriever.retrieve_chunks(session, UUID(c.id), "Explain Raft leader behavior")
            assert hits and hits[0].chunk_id == UUID(ch1.id)
            assert hits[0].semantic_score >= 0.9
            assert query_models_seen[-1] == "nvidia/nemotron-3.5-embed-1b:free"
    finally:
        engine.dispose()
