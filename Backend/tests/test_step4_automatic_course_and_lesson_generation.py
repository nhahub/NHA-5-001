"""Step 4 tests: Dynamic Course Design, single-pass internal validation, and automatic Lesson Writing."""

import io
import json
from types import SimpleNamespace
from uuid import UUID

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from sqlalchemy import select
from sqlalchemy.orm import Session

from AI_Modules.CourseDesign.course_designer import CourseDesigner
from AI_Modules.CourseDesign.hierarchical_workflow import (
    ContentAnalystAgent,
    HierarchicalCourseDesigner,
    OutlineReviewerAgent,
)
from AI_Modules.CourseDesign.schemas import CourseDesignBatchOutput, LessonDesign, ModuleDesign
from AI_Modules.Extraction.schemas import (
    ContentExtractionOutput,
    DifficultyLevel,
    ExtractedChunk,
    ExtractedConcept,
)
from langchain_core.messages import AIMessage, ToolMessage
from Backend.services import course_graph, lesson_writer
from Backend.services.lesson_writer import LessonDraft
from Backend.services.llm_gateway import LLMChatResult
from Backend.tests.test_scope_acceptance import app
from Database.models.all_models import AIRun, Course, LessonVersion, WorkflowTask


def _build_pdf(pages_lines: list[list[str]]) -> bytes:
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    for lines in pages_lines:
        page = writer.add_blank_page(612, 792)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})}
        )
        ops = ["BT /F1 11 Tf 40 730 Td"]
        for idx, line in enumerate(lines):
            safe = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            if idx == 0:
                ops.append(f"({safe}) Tj")
            else:
                ops.append(f"0 -22 Td ({safe}) Tj")
        ops.append("ET")
        stream = DecodedStreamObject()
        stream.set_data(" ".join(ops).encode("latin1"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_dynamic_module_and_lesson_counts_adapt_to_scope_with_zero_reviewer_llm_calls():
    class CountingGateway:
        settings = SimpleNamespace(LLM_ENABLED=True, LLM_INFERENCE_POLICY="cloud_only")
        last_telemetry = None

        def __init__(self) -> None:
            self.schemas: list[str] = []

        def is_enabled(self, profile: str = "default") -> bool:
            return profile == "structured_json"

        def generate_structured(self, *, schema, **kwargs):
            self.schemas.append(schema.__name__)
            raise AssertionError(f"Reviewer LLM call should not happen: {schema.__name__}")

    def _make_extraction(topic_total: int) -> ContentExtractionOutput:
        doc_id = UUID("00000000-0000-0000-0000-000000000101")
        chunks = [
            ExtractedChunk(
                chunk_id=UUID(f"00000000-0000-0000-0000-{i + 1:012d}"),
                document_id=doc_id,
                chunk_index=i,
                page_number=(i % 4) + 1,
                text_content=(
                    f"Topic {i + 1}: Detailed definition and derivation for domain concept {i + 1}."
                ),
                token_count=20,
            )
            for i in range(topic_total)
        ]
        concepts = [
            ExtractedConcept(
                concept_id=UUID(f"00000000-0000-0000-0001-{i + 1:012d}"),
                name=f"Domain Topic {i + 1}",
                description=f"Formal definition and application of topic {i + 1}.",
                difficulty=DifficultyLevel.BEGINNER if i < topic_total // 2 else DifficultyLevel.ADVANCED,
                prerequisite_names=[f"Domain Topic {i}"] if i > 0 and i % 3 != 0 else [],
                source_chunk_ids=[chunks[i].chunk_id],
            )
            for i in range(topic_total)
        ]
        return ContentExtractionOutput(
            course_id=UUID("00000000-0000-0000-0002-000000000001"),
            chunks=chunks,
            concepts=concepts,
        )

    small_ext = _make_extraction(2)
    large_ext = _make_extraction(8)

    analyst = ContentAnalystAgent()
    designer = HierarchicalCourseDesigner()
    reviewer = OutlineReviewerAgent()
    gw = CountingGateway()

    small_analysis = analyst.analyze(small_ext, "Small course", gateway=None)
    large_analysis = analyst.analyze(large_ext, "Large course", gateway=None)

    small_design, _ = designer.design_hierarchically(small_ext, small_analysis, gateway=None)
    large_design, _ = designer.design_hierarchically(large_ext, large_analysis, gateway=None)

    small_lessons = sum(len(m.lessons) for m in small_design.modules)
    large_lessons = sum(len(m.lessons) for m in large_design.modules)
    assert len(small_design.modules) < len(large_design.modules)
    assert small_lessons == 2
    assert large_lessons == 8

    # OutlineReviewerAgent performs code-level validation only (0 LLM calls even when gateway enabled).
    review_decision, trace = reviewer.review(large_design, large_ext, gateway=gw)
    assert review_decision.passed is True
    assert review_decision.decision == "APPROVED"
    assert gw.schemas == []
    assert trace.provider == "deterministic"

    # CourseDesigner prompt explicitly includes internal quality validation instructions.
    prompt_spec = CourseDesigner().generate_llm_prompt(large_ext)
    assert "INTERNAL QUALITY CHECKS" in prompt_spec["system_instruction"]
    assert "DYNAMICALLY" in prompt_spec["system_instruction"]


def test_end_to_end_process_generates_all_lessons_automatically_with_math_code_and_zero_reviewer_calls(app, monkeypatch):
    client, engine, storage, headers, course_id = app
    base = f"/api/v1/courses/{course_id}"

    # Build a multi-topic academic PDF with 6 concepts (>5 so batch cap would drop #6 if manual limit applied),
    # plus mathematical notation and programming logic.
    pdf_bytes = _build_pdf(
        [
            [
                "Linear Regression is defined as predicting scalar outputs via y = w^T x + b.",
                "Gradient Descent is defined as the iterative optimization algorithm minimizing loss J(w).",
                "Gradient Descent requires Linear Regression.",
            ],
            [
                "Mean Squared Error is defined as MSE = (1/n) sum (y_i - y_hat_i)^2.",
                "Mean Squared Error requires Gradient Descent.",
                "Feature Scaling is defined as normalizing numeric inputs across training features before gradient updates.",
            ],
            [
                "Logistic Regression is defined as applying the sigmoid function sigma(z) = 1 / (1 + e^-z).",
                "Logistic Regression requires Gradient Descent.",
                "Regularization Penalty is defined as adding lambda * ||w||^2 to mitigate model overfitting.",
            ],
        ]
    )
    assert (
        client.post(
            f"{base}/documents",
            headers=headers[0],
            files=[("files", ("ml_foundations.pdf", pdf_bytes, "application/pdf"))],
        ).status_code
        == 201
    )

    class AutoPipelineGateway:
        settings = SimpleNamespace(LLM_ENABLED=True, LLM_INFERENCE_POLICY="cloud_only")
        last_telemetry = None

        def __init__(self) -> None:
            self.writer_calls = 0
            self.schema_names: list[str] = []

        def close(self) -> None:
            pass

        def is_enabled(self, profile: str = "default") -> bool:
            return profile == "structured_json"

        def invoke_messages(self, messages, **kwargs):
            evidence = [m for m in messages if isinstance(m, ToolMessage)]
            if evidence:
                message = AIMessage(content="Authorized source inspection complete; consolidated topic analysis ready.")
            else:
                manifest = json.loads(messages[1].content.split("Authorized source manifest: ", 1)[1])
                message = AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "read_sources",
                            "id": "auto-read-1",
                            "args": {"chunk_ids": [item["id"] for item in manifest[:3]]},
                        }
                    ],
                )
            return LLMChatResult(
                message=message,
                text=str(message.content),
                tool_calls=message.tool_calls,
                provider="mock-free-provider",
                model="mock-chat-v1",
                fallback_used=False,
            )

        def generate_structured(self, *, system_prompt, user_prompt, schema, profile="structured_json", validator=None, **kwargs):
            self.schema_names.append(schema.__name__)
            if schema.__name__ == "_TopicConsolidationPayload":
                payload = json.loads(user_prompt)
                self.last_telemetry = {"provider": "mock-free-provider", "model": "mock-analyst-v1"}
                return schema(
                    topics=[
                        {
                            "canonical_title": c["name"],
                            "summary": f"Canonical topic covering {c['name']}.",
                            "concept_ids": [UUID(c["concept_id"])],
                        }
                        for c in payload["concepts"]
                    ]
                )
            if schema is CourseDesignBatchOutput:
                assert "INTERNAL QUALITY SELF-CHECK" in system_prompt
                payload = json.loads(user_prompt)
                topics_by_id = {t["topic_id"]: t for t in payload["topics"]}
                mods = []
                for mod_bp in payload["batch_modules"]:
                    lessons = []
                    for li, tid in enumerate(mod_bp["topic_ids"], start=1):
                        topic = topics_by_id[tid]
                        lessons.append(
                            LessonDesign(
                                lesson_sequence=li,
                                title=f"Study Guide: {topic['title']}",
                                estimated_minutes=15,
                                learning_objectives=[
                                    f"Understand core theory of {topic['title']}",
                                    f"Apply workflows for {topic['title']}",
                                ],
                                target_concept_ids=[UUID(cid) for cid in topic["concept_ids"]],
                                source_chunk_ids=[UUID(chid) for chid in topic["source_chunk_ids"]],
                            )
                        )
                    mods.append(
                        ModuleDesign(
                            module_sequence=mod_bp["module_sequence"],
                            title=mod_bp["title"],
                            description=mod_bp["description"],
                            lessons=lessons,
                        )
                    )
                res = CourseDesignBatchOutput(modules=mods)
                self.last_telemetry = {"provider": "mock-free-provider", "model": "mock-designer-v1"}
                return validator(res) if validator else res
            if schema is LessonDraft:
                assert "INTERNAL QUALITY SELF-CHECK" in system_prompt
                self.writer_calls += 1
                ctx = json.loads(user_prompt)["lesson"]
                s0 = ctx["sources"][0]
                s_last = ctx["sources"][-1]
                q0 = s0["text"][:80]
                q_last = s_last["text"][:80]
                objs = ctx["objectives"]
                draft = LessonDraft.model_validate(
                    {
                        "sections": [
                            {
                                "heading": f"Core Theory: {ctx['title']}",
                                "explanation": (
                                    f"{s0['text']} Notice the formal formulation $$y = w^T x + b$$ and step-by-step "
                                    f"study intuition covering {objs[0]}.\n\n```python\ndef predict(w, x, b):\n    return sum(wi * xi for wi, xi in zip(w, x)) + b\n```"
                                ),
                                "key_points": [f"Connect documented rules directly to {objs[0]}."],
                                "examples": [f"Walk through the source formulation for {objs[0]} step by step."],
                                "question": f"How is {ctx['title']} formulated from the documented source?",
                                "answer": q0,
                                "objective_indices": list(range(len(objs))),
                                "evidence": [{"chunk_id": s0["chunk_id"], "quote": q0}],
                            },
                            {
                                "heading": f"Applied Study & Verification: {ctx['title']}",
                                "explanation": (
                                    f"{s_last['text']} This study guide demonstrates how {objs[-1]} preserves "
                                    "documented rigor without unverified claims."
                                ),
                                "key_points": [f"Apply documented checks cleanly to satisfy {objs[-1]}."],
                                "examples": [f"Verify every requirement of {objs[-1]} against the source passage."],
                                "question": f"Why is source grounding essential when studying {ctx['title']}?",
                                "answer": q_last,
                                "objective_indices": list(range(len(objs))),
                                "evidence": [{"chunk_id": s_last["chunk_id"], "quote": q_last}],
                            },
                        ]
                    }
                )
                self.last_telemetry = {"provider": "mock-free-provider", "model": "mock-writer-v1", "usage": {"output_tokens": 350}}
                return validator(draft) if validator else draft

            raise ValueError(f"Unexpected schema call in gateway: {schema.__name__}")

    gw = AutoPipelineGateway()
    monkeypatch.setattr(lesson_writer, "LLMGateway", lambda: gw)
    monkeypatch.setattr(course_graph, "LLMGateway", lambda *a, **k: gw)

    # Single automatic trigger: POST /process (NO manual approve, NO manual generate-lessons!)
    proc = client.post(f"{base}/process", headers=headers[0])
    assert proc.status_code == 202
    job_state = client.get(f"{base}/jobs/{proc.json()['job_id']}", headers=headers[0]).json()
    wf = client.get(f"{base}/workflow", headers=headers[0]).json()
    assert job_state["status"] == "COMPLETED", f"job={job_state} wf={wf}"
    assert wf["course_status"] == "APPROVED", wf
    assert wf["completed_tasks"] == 3
    task_types = {t["task_type"]: t["status"] for t in wf["tasks"]}
    assert task_types == {"EXTRACTION": "COMPLETED", "COURSE_DESIGN": "COMPLETED", "LESSON_WRITING": "COMPLETED"}

    # Zero separate reviewer LLM calls ever executed!
    assert "LessonReviewPayload" not in gw.schema_names
    assert "_SemanticReviewPayload" not in gw.schema_names

    # Every single lesson (>5!) was generated automatically and is immediately ready to study!
    availability = client.get(f"{base}/lesson-content", headers=headers[0]).json()
    with Session(engine) as session:
        from Database.models.all_models import ReviewResult
        lesson_reviews = [
            (r.lesson_id, r.decision, r.findings_json)
            for r in session.scalars(select(ReviewResult).where(ReviewResult.target_type == "LESSON")).all()
        ]
    assert availability["total"] >= 6
    assert availability["ready"] == availability["total"], f"availability={availability} reviews={lesson_reviews}"
    assert gw.writer_calls == availability["total"]
    assert all(item["status"] == "ready" for item in availability["lessons"])

    # Study endpoint returns full educational explanations, LaTeX math, fenced code, and page source citations!
    first_lesson_id = availability["lessons"][0]["lesson_id"]
    lesson_payload = client.get(f"{base}/lessons/{first_lesson_id}/content", headers=headers[0]).json()
    assert lesson_payload["status"] == "ready"
    assert lesson_payload["review_status"] == "REVIEWED"
    assert "$$y = w^T x + b$$" in lesson_payload["sections"][0]["explanation"]
    assert "```python" in lesson_payload["sections"][0]["explanation"]
    assert lesson_payload["source_refs"][0]["page_number"] >= 1

    with Session(engine) as session:
        assert session.get(Course, course_id).status == "APPROVED"
        versions = session.scalars(select(LessonVersion)).all()
        assert len(versions) == availability["total"]
        assert all(v.status == "REVIEWED" for v in versions)
        ai_roles = {r.agent_role for r in session.scalars(select(AIRun)).all()}
        assert "REVIEWER" not in ai_roles


def test_course_is_not_marked_approved_if_lesson_writing_fails(app, monkeypatch):
    from Backend.services.workflow_controller import WorkflowController

    client, engine, storage, headers, course_id = app
    base = f"/api/v1/courses/{course_id}"
    pdf_bytes = _build_pdf(
        [
            [
                "Logistic Regression is defined as modeling binary probabilities with sigmoid outputs.",
                "Gradient Descent optimizes log-likelihood across labeled training examples.",
            ]
        ]
    )
    assert (
        client.post(
            f"{base}/documents",
            headers=headers[0],
            files=[("files", ("readiness_check.pdf", pdf_bytes, "application/pdf"))],
        ).status_code
        == 201
    )

    monkeypatch.setattr(
        lesson_writer,
        "run_lesson_batch",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("Simulated lesson failure")),
    )
    monkeypatch.setattr(WorkflowController, "MAX_RETRIES", 0)

    proc = client.post(f"{base}/process", headers=headers[0])
    assert proc.status_code == 202
    job_state = client.get(f"{base}/jobs/{proc.json()['job_id']}", headers=headers[0]).json()
    wf = client.get(f"{base}/workflow", headers=headers[0]).json()
    assert job_state["status"] == "FAILED"
    assert wf["course_status"] == "FAILED"
    with Session(engine) as session:
        assert session.get(Course, course_id).status != "APPROVED"

