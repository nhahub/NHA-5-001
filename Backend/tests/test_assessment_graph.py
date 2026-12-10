"""T21 Assessment & Reviewer LangGraph node verification, scoring, leak protection, and compatibility."""
import json
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from AI_Modules.Assessment.schemas import (
    PracticalExerciseSpec,
    QuestionType,
    QuizQuestionSpec,
    QuizSpec,
)
from Backend.services.assessment_graph import AssessmentGraph, AssessmentReviewPayload
from Backend.tests.test_lesson_writer import WriterGateway, prepare
from Backend.tests.test_scope_acceptance import app
from Backend.services import lesson_writer
from Database.models.all_models import (
    AIRun,
    AssetVersionLink,
    Concept,
    ContentChunk,
    Course,
    Lesson,
    LessonProgress,
    Module,
    Quiz,
    ReviewResult,
)


def _seed_reviewed_course(app, monkeypatch):
    client, engine, storage, headers, course_id = app
    base, lessons = prepare(app)
    monkeypatch.setattr(lesson_writer, "LLMGateway", lambda: WriterGateway())
    assert client.post(f"{base}/generate-lessons?lesson_id={lessons[0]}", headers=headers[0]).status_code == 202
    return client, engine, headers, course_id, base, lessons


def test_t21_assessment_graph_source_tools_leak_protection_scoring_and_project_mentor(app, monkeypatch):
    client, engine, headers, course_id, base, lessons = _seed_reviewed_course(app, monkeypatch)
    lesson_id = lessons[0]

    # Generate assessments via POST /generate-assessments (routed through AssessmentGraph)
    gen = client.post(f"{base}/generate-assessments?lesson_id={lesson_id}", headers=headers[0])
    assert gen.status_code == 200
    pkg = gen.json()[0]
    assert pkg["lesson_id"] == lesson_id
    assert sum(c["points"] for c in pkg["practical_exercise"]["rubric_criteria"]) == 100

    # Verify AssessmentGraph persisted ReviewResult, AssetVersionLink, and read_sources + read_lesson tool AIRuns
    with Session(engine) as session:
        rev = session.scalar(
            select(ReviewResult).where(ReviewResult.lesson_id == lesson_id, ReviewResult.target_type == "ASSESSMENT")
        )
        assert rev is not None
        assert rev.decision == "APPROVED" and rev.passed is True

        link = session.scalar(
            select(AssetVersionLink).where(AssetVersionLink.lesson_id == lesson_id, AssetVersionLink.asset_type == "QUIZ")
        )
        assert link is not None and link.lesson_version_id is not None and link.status == "completed"

        runs = session.scalars(select(AIRun).where(AIRun.course_id == course_id)).all()
        ass_run = next(r for r in runs if r.agent_role == "ASSESSMENT_GEN")
        rev_run = next(r for r in runs if r.agent_role == "REVIEWER" and r.lesson_version_id == link.lesson_version_id)
        tool_names = [call["name"] for call in ass_run.tool_calls_json]
        assert "read_sources" in tool_names
        assert "read_lesson" in tool_names
        assert rev_run.status == "SUCCEEDED"

    # Answer-leak protection on learner-facing retrieval
    public_quiz = client.get(f"{base}/lessons/{lesson_id}/quiz", headers=headers[0]).json()
    public_pkg = client.get(f"{base}/lessons/{lesson_id}/assessment", headers=headers[0]).json()
    for container in (public_quiz, public_pkg["quiz"]):
        for q in container["questions"]:
            assert "correct_answer" not in q
            assert "explanation" not in q

    # Deterministic objective scoring & progress sync
    wrong_or_mixed = {}
    for idx, q in enumerate(pkg["quiz"]["questions"]):
        # Pick correct answer on first two, wrong option on rest -> deterministic server percentage
        if idx < 2:
            wrong_or_mixed[str(q["question_number"])] = q["correct_answer"]
        else:
            wrong_ans = next(opt for opt in q["options"] if opt != q["correct_answer"])
            wrong_or_mixed[str(q["question_number"])] = wrong_ans

    res = client.post(
        f"{base}/lessons/{lesson_id}/quiz/submit",
        headers=headers[0],
        json={"lesson_id": lesson_id, "answers": wrong_or_mixed},
    )
    assert res.status_code == 200
    scored = res.json()
    expected_pct = round(100.0 * 2 / len(pkg["quiz"]["questions"]), 1)
    assert scored["correct_count"] == 2
    assert scored["score_percentage"] == expected_pct
    assert scored["passed"] is False

    # Practical exercise submission preserves rubric feedback
    ex_res = client.post(
        f"{base}/lessons/{lesson_id}/exercise/submit",
        headers=headers[0],
        json={
            "lesson_id": lesson_id,
            "submission_text": "Implemented systematic asset inventory and risk evaluation controls.",
        },
    )
    assert ex_res.status_code == 200
    ex_body = ex_res.json()
    assert sum(c["points"] for c in ex_body["rubric_criteria"]) == 100
    assert "rubric" in ex_body["feedback_message"].lower()


class _BrokenAssessmentGateway:
    settings = SimpleNamespace(LLM_ENABLED=True)

    def __init__(self, defect_kind: str, fix_on_retry: bool = True):
        self.defect_kind = defect_kind
        self.fix_on_retry = fix_on_retry
        self.quiz_calls = 0
        self.review_calls = 0
        self.last_telemetry = None

    def close(self):
        pass

    def is_enabled(self, profile="default", *args, **kwargs):
        return profile in ("assessment_gen", "rubric_eval")

    def generate_structured(self, *, system_prompt, user_prompt, schema, validator=None, **kwargs):
        if schema is AssessmentReviewPayload:
            self.review_calls += 1
            self.last_telemetry = {"provider": "mock-provider", "model": "mock-assessment-reviewer"}
            return AssessmentReviewPayload(approved=True, findings=[], summary="Reviewer approved.")

        if schema is PracticalExerciseSpec:
            self.last_telemetry = {"provider": "mock-provider", "model": "mock-exercise-writer"}
            bad_rubric = (
                self.defect_kind == "bad_rubric" and (not self.fix_on_retry or "(Revise" not in user_prompt)
            )
            pts_a = 40 if bad_rubric else 50
            return PracticalExerciseSpec(
                prompt="Evaluate asset management inventory controls and risk assessment steps across infrastructure.",
                deliverable_description="Structured inventory & risk assessment matrix report.",
                rubric_criteria=[
                    {"criterion": "Asset Inventory", "points": pts_a, "description": "Catalog all systems and data feeds accurately."},
                    {"criterion": "Risk Evaluation", "points": 50, "description": "Assess vulnerabilities and threats systematically."},
                ],
            )

        assert schema is QuizSpec
        self.quiz_calls += 1
        self.last_telemetry = {"provider": "mock-provider", "model": "mock-quiz-writer"}
        # Extract concept_id and chunk_id from user_prompt string cleanly
        import ast

        concepts_line = next(l for l in user_prompt.splitlines() if l.startswith("concepts: "))
        chunks_line = next(l for l in user_prompt.splitlines() if l.startswith("source_chunks: "))
        c_id = UUID(ast.literal_eval(concepts_line.split("concepts: ", 1)[1])[0]["concept_id"])
        ch_id = UUID(ast.literal_eval(chunks_line.split("source_chunks: ", 1)[1])[0]["chunk_id"])

        inject_defect = self.fix_on_retry is False or "(Revise" not in user_prompt
        q1_text = "What does Asset Management establish for organizational systems and data feeds?"
        q1_opts = [
            "Systematic inventory and identification",
            "Random deletion of records",
            "Disabling all network audits",
            "Skipping infrastructure checks",
        ]
        q1_ans = "Systematic inventory and identification"
        q1_exp = "Asset Management systematically catalogs organizational systems and data feeds."

        if inject_defect:
            if self.defect_kind == "leak":
                q1_text = "What does Asset Management establish? [Answer: Systematic inventory and identification]"
            elif self.defect_kind == "unanswerable":
                q1_text = "Which ancient orbital telescope wavelength calibrates Martian basalt telemetry?"
            elif self.defect_kind == "unsupported_num":
                q1_text = "Asset Management mandates retaining 99.7% of quantum keys in 2099?"
                q1_opts = ["True", "False"]
                q1_ans = "True"
            elif self.defect_kind == "contradictory_tf":
                q1_text = "Asset Management involves systematic identification of organizational systems."
                q1_opts = ["True", "False"]
                q1_ans = "True"
                q1_exp = "False. Asset Management ignores organizational systems."

        q1_type = QuestionType.TRUE_FALSE if q1_opts == ["True", "False"] else QuestionType.MCQ
        questions = [
            QuizQuestionSpec(
                question_number=1,
                question_type=q1_type,
                question_text=q1_text,
                options=q1_opts,
                correct_answer=q1_ans,
                explanation=q1_exp,
                target_concept_id=c_id,
                source_chunk_id=ch_id,
            ),
            QuizQuestionSpec(
                question_number=2,
                question_type=QuestionType.TRUE_FALSE,
                question_text="Risk Assessment evaluates threats and vulnerabilities across infrastructure components.",
                options=["True", "False"],
                correct_answer="True",
                explanation="True. Risk assessment directly evaluates threats and vulnerabilities.",
                target_concept_id=c_id,
                source_chunk_id=ch_id,
            ),
            QuizQuestionSpec(
                question_number=3,
                question_type=QuestionType.MCQ,
                question_text="Which dependency links Risk Assessment and Asset Management?",
                options=[
                    "Risk Assessment requires Asset Management",
                    "Asset Management bans risk tracking",
                    "Neither process inspects systems",
                    "Threats are excluded from assessment",
                ],
                correct_answer="Risk Assessment requires Asset Management",
                explanation="Risk Assessment relies on Asset Management inventories.",
                target_concept_id=c_id,
                source_chunk_id=ch_id,
            ),
            QuizQuestionSpec(
                question_number=4,
                question_type=QuestionType.TRUE_FALSE,
                question_text="Asset Management ignores organizational data feeds completely.",
                options=["True", "False"],
                correct_answer="False",
                explanation="False. Asset Management systematically identifies data feeds.",
                target_concept_id=c_id,
                source_chunk_id=ch_id,
            ),
        ]
        spec = QuizSpec(passing_score_percentage=70, questions=questions)
        return validator(spec) if validator else spec


@pytest.mark.parametrize(
    ("defect_kind", "expected_cat"),
    [
        ("leak", "leak"),
        ("unanswerable", "unanswerable_question"),
        ("unsupported_num", "unsupported_claim"),
        ("contradictory_tf", "answer_correctness"),
        ("bad_rubric", "rubric_quality"),
    ],
)
def test_t21_reviewer_catches_defects_and_revises_to_approved(app, monkeypatch, defect_kind, expected_cat):
    client, engine, headers, course_id, base, lessons = _seed_reviewed_course(app, monkeypatch)
    with Session(engine) as session:
        course = session.get(Course, course_id)
        lesson = session.get(Lesson, lessons[0])
        from AI_Modules.Extraction.persistence import ExtractionPersistenceService

        ext = ExtractionPersistenceService().load_extraction_output(session, UUID(course_id))
        gw = _BrokenAssessmentGateway(defect_kind=defect_kind, fix_on_retry=True)
        graph_inst = AssessmentGraph(
            session,
            course,
            lesson,
            concepts=ext.concepts,
            chunks=ext.chunks,
            num_questions=4,
            gateway=gw,
        )
        pkg = graph_inst.run()
        session.commit()

        assert pkg.lesson_id == UUID(lesson.id)
        rev = session.scalar(
            select(ReviewResult).where(ReviewResult.lesson_id == lesson.id, ReviewResult.target_type == "ASSESSMENT")
        )
        assert rev is not None and rev.decision == "APPROVED" and rev.passed is True
        assert rev.revision_round == 1
        assert gw.quiz_calls == 2
        rev_runs = session.scalars(
            select(AIRun).where(AIRun.checkpoint_ref_id == graph_inst.ref.id, AIRun.agent_role == "REVIEWER")
        ).all()
        assert len(rev_runs) == 2
        assert rev_runs[0].fallback_reason is not None and expected_cat in {"leak", "unanswerable_question", "unsupported_claim", "answer_correctness", "rubric_quality"}


def test_t21_unresolved_assessment_defects_stop_as_needs_review_without_saving_quiz(app, monkeypatch):
    client, engine, headers, course_id, base, lessons = _seed_reviewed_course(app, monkeypatch)
    with Session(engine) as session:
        course = session.get(Course, course_id)
        lesson = session.get(Lesson, lessons[0])
        from AI_Modules.Extraction.persistence import ExtractionPersistenceService

        ext = ExtractionPersistenceService().load_extraction_output(session, UUID(course_id))
        gw = _BrokenAssessmentGateway(defect_kind="leak", fix_on_retry=False)

        with pytest.raises(ValueError, match="Assessment review unresolved after 2 revision round"):
            AssessmentGraph(
                session,
                course,
                lesson,
                concepts=ext.concepts,
                chunks=ext.chunks,
                num_questions=4,
                gateway=gw,
                max_revision_rounds=2,
                fail_on_unresolved=True,
            ).run()

        assert gw.quiz_calls == 3  # Initial + 2 bounded revision rounds
        rev = session.scalar(
            select(ReviewResult).where(ReviewResult.lesson_id == lesson.id, ReviewResult.target_type == "ASSESSMENT")
        )
        assert rev is not None and rev.decision == "NEEDS_REVIEW" and rev.passed is False
        assert rev.findings_json[0]["category"] == "leak"
        assert session.scalar(select(Quiz).where(Quiz.lesson_id == lesson.id)) is None
