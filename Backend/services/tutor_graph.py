"""Request-scoped Tutor LangGraph using authorized LangChain tools (T18)."""
import json
import time
from typing import TypedDict
from uuid import UUID, uuid4

from langgraph.graph import END, START, StateGraph

from AI_Modules.Tutor_RAG.retriever import RetrievedChunk, STOPWORDS, stem_token, tokenize
from AI_Modules.Tutor_RAG.schemas import TutorQueryRequest, TutorResponseOutput
from AI_Modules.Tutor_RAG.tutor_engine import (
    MIN_GROUNDING_CONFIDENCE, MIN_TERM_OVERLAP_RATIO, TutorEngine,
)
from Backend.services.agent_tools import build_course_tools
from Database.models.all_models import AIRun, Course

MAX_EVIDENCE_CHUNKS = 3
SOURCE_CHARS = 1200
CONTEXT_CHARS = MAX_EVIDENCE_CHUNKS * SOURCE_CHARS
PROGRESS_CHARS = 1000
MAX_TOOL_CALLS = 3


class TutorState(TypedDict, total=False):
    hits: list[dict]
    chunks: list[RetrievedChunk]
    learning_context: str
    response: TutorResponseOutput


class TutorGraph:
    """A fresh graph per question; no shared learner state or conversation checkpoint."""

    def __init__(self, session, course_id, user_id, engine: TutorEngine):
        self.session, self.course_id, self.user_id = session, str(course_id), str(user_id)
        course = session.get(Course, self.course_id)
        if course is None or course.user_id != self.user_id:
            raise PermissionError("Authorized course ownership check failed.")
        self.engine = engine
        self.registry = build_course_tools(
            session, course_id, user_id, retriever=engine.retriever,
            source_excerpt_chars=SOURCE_CHARS, progress_limit=10,
        )
        self.calls, self.nodes = [], []
        self.run_id = str(uuid4())
        self.model_trace = {}
        self.context_chars = 0

    def _call(self, name, arguments):
        if len(self.calls) >= MAX_TOOL_CALLS:
            raise ValueError("Tutor tool-call budget exhausted")
        call = {"tool": name, "status": "STARTED"}
        # Trace references/budgets, not learner questions, source bodies, or progress records.
        call["arguments"] = {k: v for k, v in arguments.items() if k != "query"}
        self.calls.append(call)
        started = time.perf_counter()
        try:
            result = json.loads(self.registry.by_name[name].invoke(arguments))
            call["status"] = "SUCCEEDED"
            call["result_count"] = len(result.get("results", result.get("sources", result.get("lessons", []))))
            return result
        except Exception:
            call["status"] = "FAILED"
            raise
        finally:
            call["duration_ms"] = round((time.perf_counter() - started) * 1000)

    def run(self, request: TutorQueryRequest) -> TutorResponseOutput:
        def search(state):
            self.nodes.append("search")
            result = self._call("search_course", {
                "query": request.query, "top_k": request.top_k,
                "lesson_id": str(request.lesson_id) if request.lesson_id else None,
            })
            return {"hits": result["results"][:request.top_k]}

        def route(state):
            hits = state["hits"]
            if not hits or hits[0]["confidence"] < MIN_GROUNDING_CONFIDENCE:
                return "abstain"
            semantic_ok = hits[0].get("semantic_score", 0.0) >= 0.62
            if hits[0]["term_overlap_ratio"] < MIN_TERM_OVERLAP_RATIO and not semantic_ok:
                return "abstain"
            return "read"

        def read(state):
            self.nodes.append("read")
            hits = state["hits"][:MAX_EVIDENCE_CHUNKS]
            sources = self._call("read_sources", {"chunk_ids": [h["chunk_id"] for h in hits]})["sources"]
            by_id = {s["id"]: s for s in sources}
            query_stems = {stem_token(t) for t in tokenize(request.query) if t not in STOPWORDS}
            chunks = []
            for hit in hits:
                source = by_id[hit["chunk_id"]]
                if source["page"] != hit["page_number"] or source["page"] < 1:
                    raise ValueError("Source page changed during retrieval")
                text = source["text"][:SOURCE_CHARS]
                self.context_chars += len(text)
                stems = {stem_token(t) for t in tokenize(text)}
                overlap = len(query_stems & stems) / max(len(query_stems), 1)
                # A full-chunk match outside the bounded excerpt is not usable evidence unless semantically strong.
                semantic_ok = hit.get("semantic_score", 0.0) >= 0.62
                if not text.strip() or (overlap < MIN_TERM_OVERLAP_RATIO and not semantic_ok):
                    continue
                chunks.append(RetrievedChunk(
                    chunk_id=UUID(hit["chunk_id"]), document_name=hit["document_name"],
                    page_number=source["page"], text_content=text, section_header=None,
                    matched_text_excerpt=self.engine.retriever._extract_best_excerpt(text, tokenize(request.query)),
                    score=hit["score"], confidence=hit["confidence"], term_overlap_ratio=overlap,
                    semantic_score=float(hit.get("semantic_score", 0.0)),
                ))
            return {"chunks": chunks}

        def progress(state):
            self.nodes.append("progress")
            data = self._call("get_learning_progress", {})
            # Deterministic status only: user-controlled titles are excluded from pacing context.
            lessons = data["lessons"]
            if request.lesson_id:
                lessons = [item for item in lessons if item["lesson_id"] == str(request.lesson_id)]
            context = json.dumps({"sampled_lessons": [
                {"status": item["status"], "video_completed": item["video_completed"], "quiz_completed": item["quiz_completed"]}
                for item in lessons[:5]
            ]})[:PROGRESS_CHARS]
            return {"learning_context": context}

        def synthesize(state):
            self.nodes.append("synthesize")
            return {"response": self.engine.answer_from_chunks(request.query, state["chunks"], state.get("learning_context"), self.model_trace)}

        def abstain(state):
            self.nodes.append("abstain")
            return {"response": self.engine.answer_from_chunks(request.query, [])}

        builder = StateGraph(TutorState)
        for name, node in (("search", search), ("read", read), ("progress", progress), ("synthesize", synthesize), ("abstain", abstain)):
            builder.add_node(name, node)
        builder.add_edge(START, "search")
        builder.add_conditional_edges("search", route, {"read": "read", "abstain": "abstain"})
        builder.add_conditional_edges("read", lambda s: "progress" if s["chunks"] else "abstain", {"progress": "progress", "abstain": "abstain"})
        builder.add_edge("progress", "synthesize")
        builder.add_edge("synthesize", END)
        builder.add_edge("abstain", END)
        started = time.perf_counter()
        status = "FAILED"
        try:
            result = builder.compile().invoke({}, config={"recursion_limit": 8})
            status = "SUCCEEDED"
            return result["response"]
        finally:
            self.session.add(AIRun(
                id=self.run_id, course_id=self.course_id, user_id=self.user_id,
                agent_role="TUTOR", node_name="tutor_tool_graph", provider=self.model_trace.get("provider", "deterministic"),
                model=self.model_trace.get("model", "bounded-tool-routing"), prompt_version="tutor-graph-v2",
                fallback_used=bool(self.model_trace.get("fallback_used", False)),
                fallback_reason=self.model_trace.get("fallback_reason"),
                inference_policy=getattr(getattr(self.engine.llm_gateway, "settings", None), "LLM_INFERENCE_POLICY", "cloud_with_local_fallback"),
                status=status, tool_calls_json=self.calls,
                duration_ms=round((time.perf_counter() - started) * 1000),
                usage_json={"nodes": self.nodes, "requested_top_k": request.top_k,
                    "evidence_chunk_limit": MAX_EVIDENCE_CHUNKS, "context_char_limit": CONTEXT_CHARS,
                    "context_chars": self.context_chars, "progress_char_limit": PROGRESS_CHARS,
                    "tool_call_limit": MAX_TOOL_CALLS, "model_call": self.model_trace, "trace_scope": "tool orchestration and synthesis"},
            ))
            self.session.commit()
