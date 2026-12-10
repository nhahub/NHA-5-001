"""T15 Reviewer -> Writer LangGraph revision loop and failure isolation tests."""
import json
from types import SimpleNamespace

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from Backend.services import lesson_writer
from Backend.services.lesson_writer import LessonDraft, LessonWriter
from Backend.tests.test_lesson_writer import prepare
from Backend.tests.test_scope_acceptance import app
from Database.models.all_models import AIRun, GraphCheckpointRef, LessonVersion, ProcessingJob, ReviewResult


class ScriptedRevisionGateway:
    """Mock LLM gateway emitting controlled Writer defects on round 0 and optionally fixing on revision."""

    settings = SimpleNamespace(LLM_ENABLED=True)

    def __init__(self, mode: str, fix_on_round: int | None = 1, llm_review_reject_once: bool = False):
        self.mode = mode
        self.fix_on_round = fix_on_round
        self.llm_review_reject_once = llm_review_reject_once
        self.writer_requests: list[dict] = []
        self.reviewer_requests: list[dict] = []
        self.last_telemetry = None

    def close(self):
        pass

    def _clean_sections(self, context: dict) -> list[dict]:
        s0 = context["sources"][0]
        s1 = context["sources"][-1]
        q0 = s0["text"][:80]
        q1 = s1["text"][:80]
        obj_text = " ".join(context["objectives"])
        return [
            {
                "heading": "Systematic Asset Inventory Foundations",
                "explanation": (
                    f"{s0['text']} Systematic identification of organizational systems and data feeds "
                    f"supports {context['objectives'][0]}."
                ),
                "key_points": ["Inventory organizational systems and data feeds consistently."],
                "examples": ["Catalog each organizational system and active data feed prior to assessment."],
                "question": "How does systematic inventory support asset identification?",
                "answer": q0,
                "objective_indices": list(range(len(context["objectives"]))),
                "evidence": [{"chunk_id": s0["chunk_id"], "quote": q0}],
            },
            {
                "heading": "Infrastructure Threat & Vulnerability Evaluation",
                "explanation": (
                    f"{s1['text']} Risk assessment evaluates threats and vulnerabilities across "
                    f"infrastructure components to address {context['objectives'][-1]}."
                ),
                "key_points": ["Evaluate infrastructure threats and vulnerabilities after asset identification."],
                "examples": ["Assess infrastructure components for threats and vulnerabilities using inventory data."],
                "question": "What does risk assessment evaluate across infrastructure components?",
                "answer": q1,
                "objective_indices": list(range(len(context["objectives"]))),
                "evidence": [{"chunk_id": s1["chunk_id"], "quote": q1}],
            },
        ]

    def generate_structured(self, *, system_prompt, user_prompt, schema, validator=None, **kwargs):
        assert schema is LessonDraft
        payload = json.loads(user_prompt)
        self.writer_requests.append(payload)
        rev_round = int(payload.get("revision_round", 0))
        context = payload["lesson"]
        sections = self._clean_sections(context)

        should_defect = self.fix_on_round is None or rev_round < self.fix_on_round
        if should_defect:
            if self.mode == "unsupported_claim":
                sections[0]["explanation"] += (
                    " Independent 2099 surveys report 99.7% of quantum telemetry routers fail overnight."
                )
            elif self.mode == "missing_objective":
                # Discuss only Asset Management (sentence 1 of source) and omit Risk Assessment objective terms.
                first_sentence = "Asset Management is defined as the systematic inventory and identification of organizational systems and data feeds."
                sections[0]["explanation"] = (
                    f"{first_sentence} Systematic identification catalogs systems cleanly."
                )
                sections[0]["key_points"] = ["Catalog organizational systems cleanly."]
                sections[0]["examples"] = ["Map data feeds during asset identification."]
                sections[1]["heading"] = "Organizational Systems Cataloging"
                sections[1]["explanation"] = (
                    f"{first_sentence} Systematic inventory documents asset records accurately."
                )
                sections[1]["key_points"] = ["Document systematic asset inventory records."]
                sections[1]["examples"] = ["Verify asset inventory entries across systems."]
                sections[1]["answer"] = first_sentence[:80]
                sections[1]["evidence"] = [{"chunk_id": context["sources"][-1]["chunk_id"], "quote": first_sentence[:80]}]
            elif self.mode == "duplication":
                sections[1]["heading"] = sections[0]["heading"]
                sections[1]["explanation"] = sections[0]["explanation"]
                sections[1]["question"] = sections[0]["question"]

        draft = LessonDraft.model_validate({"sections": sections})
        self.last_telemetry = {"provider": "mock-provider", "model": "mock-lesson-writer"}
        return validator(draft) if validator else draft


@pytest.mark.parametrize(
    ("mode", "expected_category"),
    [
        ("unsupported_claim", "unsupported_claim"),
        ("missing_objective", "missing_objective"),
        ("duplication", "duplication"),
    ],
)
def test_t15_reviewer_triggers_findings_and_accepts_corrected_revision(
    app, monkeypatch, mode, expected_category
):
    client, engine, storage, headers, course_id = app
    base, lessons = prepare(app, clean_lessons=True)
    lesson_id = lessons[0]

    # Ensure distinct objective keyword exists so missing_objective reliably detects omission.
    with Session(engine) as session:
        from Database.models.all_models import Lesson

        les = session.get(Lesson, lesson_id)
        les.learning_objectives = [
            "Identify systematic organizational systems and data feeds",
            "Evaluate threats and vulnerabilities across infrastructure components",
        ]
        session.commit()

    gateway = ScriptedRevisionGateway(mode=mode, fix_on_round=1)
    monkeypatch.setattr(lesson_writer, "LLMGateway", lambda: gateway)

    res = client.post(f"{base}/generate-lessons?lesson_id={lesson_id}", headers=headers[0])
    assert res.status_code == 202
    job_state = client.get(f"{base}/jobs/{res.json()['job_id']}", headers=headers[0]).json()
    assert job_state["status"] == "COMPLETED"

    # Writer ran round 0 (defective) -> Code validator flagged finding -> Writer revised round 1 -> Approved (0 separate Reviewer LLM calls).
    assert len(gateway.writer_requests) == 2
    assert len(gateway.reviewer_requests) == 0
    assert gateway.writer_requests[1]["revision_round"] == 1
    prior_categories = {f["category"] for f in gateway.writer_requests[1]["review_findings"]}
    assert expected_category in prior_categories

    versions = client.get(f"{base}/lessons/{lesson_id}/versions", headers=headers[0]).json()
    assert len(versions) == 1
    assert versions[0]["status"] == "REVIEWED"
    assert versions[0]["review"]["decision"] == "APPROVED"
    assert versions[0]["review"]["revision_round"] == 1

    with Session(engine) as session:
        runs = session.scalars(select(AIRun).where(AIRun.lesson_version_id == versions[0]["id"])).all()
        assert {r.agent_role for r in runs} == {"LESSON_WRITER", "CODE_VALIDATOR"}
        cp = session.scalar(select(GraphCheckpointRef).where(GraphCheckpointRef.graph_name == "lesson_writer"))
        assert cp.interrupt_payload_json["revision_round"] == 1
        assert len(cp.interrupt_payload_json["draft_history"]) == 2


def test_t15_unresolved_defects_stop_at_max_revision_rounds_as_needs_review(app, monkeypatch):
    client, engine, storage, headers, course_id = app
    base, lessons = prepare(app, clean_lessons=True)
    lesson_id = lessons[0]

    # Defect never repaired (fix_on_round=None): stops cleanly at MAX_REVISION_ROUNDS=2 (3 attempts total).
    gateway = ScriptedRevisionGateway(mode="unsupported_claim", fix_on_round=None)
    monkeypatch.setattr(lesson_writer, "LLMGateway", lambda: gateway)

    res = client.post(f"{base}/generate-lessons?lesson_id={lesson_id}", headers=headers[0])
    assert res.status_code == 202
    job_state = client.get(f"{base}/jobs/{res.json()['job_id']}", headers=headers[0]).json()
    assert job_state["status"] == "COMPLETED"
    assert len(gateway.writer_requests) == 3  # Initial + 2 bounded revisions, never infinite
    assert len(gateway.reviewer_requests) == 0  # Code-level validator makes zero extra LLM calls

    versions = client.get(f"{base}/lessons/{lesson_id}/versions", headers=headers[0]).json()
    assert versions[0]["status"] == "NEEDS_REVIEW"
    assert not versions[0]["is_active"]
    assert versions[0]["review"]["decision"] == "NEEDS_REVIEW"
    assert versions[0]["review"]["passed"] is False
    assert versions[0]["review"]["findings"][0]["category"] == "unsupported_claim"

    # Also verify fail_on_unresolved=True fails cleanly without saving a version when requested.
    with Session(engine) as session:
        job = ProcessingJob(course_id=course_id, user_id=session.get(ProcessingJob, res.json()["job_id"]).user_id, job_type="LESSON_WRITING", status="RUNNING")
        session.add(job)
        session.commit()
        strict_gw = ScriptedRevisionGateway(mode="duplication", fix_on_round=None)
        writer = LessonWriter(
            session,
            job,
            lessons[1],
            gateway=strict_gw,
            max_revision_rounds=1,
            fail_on_unresolved=True,
        )
        with pytest.raises(ValueError, match="unresolved after 1 revision round"):
            writer.run()
        assert len(strict_gw.writer_requests) == 2
        assert not session.scalars(select(LessonVersion).where(LessonVersion.lesson_id == lessons[1])).all()


def test_t15_single_pass_writer_internal_validation_uses_zero_reviewer_calls(app, monkeypatch):
    client, engine, storage, headers, course_id = app
    base, lessons = prepare(app, clean_lessons=True)
    gateway = ScriptedRevisionGateway(mode="clean", fix_on_round=0)
    monkeypatch.setattr(lesson_writer, "LLMGateway", lambda: gateway)

    res = client.post(f"{base}/generate-lessons?lesson_id={lessons[0]}", headers=headers[0])
    assert res.status_code == 202
    assert len(gateway.writer_requests) == 1
    assert len(gateway.reviewer_requests) == 0

    versions = client.get(f"{base}/lessons/{lessons[0]}/versions", headers=headers[0]).json()
    assert versions[0]["status"] == "REVIEWED"
    assert versions[0]["review"]["decision"] == "APPROVED"
    assert versions[0]["review"]["revision_round"] == 0
    assert client.get(f"{base}/lessons/{lessons[0]}/content", headers=headers[0]).json()["status"] == "ready"
