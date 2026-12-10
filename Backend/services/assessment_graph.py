"""Checkpointed LangGraph Assessment Generator & Reviewer flow with source tools (T21)."""
from __future__ import annotations

import json
import re
import time
from typing import Any, Literal, Optional, TypedDict
from uuid import NAMESPACE_URL, UUID, uuid5

from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field

from AI_Modules.Assessment.exercise_generator import PracticalExerciseGenerator
from AI_Modules.Assessment.persistence import AssessmentPersistenceService
from AI_Modules.Assessment.pipeline import AssessmentGenerationPipeline
from AI_Modules.Assessment.quiz_generator import QuizGenerator
from AI_Modules.Assessment.schemas import (
    AssessmentPackageOutput,
    QuestionType,
    QuizQuestionSpec,
    QuizSpec,
)
from AI_Modules.Extraction.schemas import ExtractedChunk, ExtractedConcept
from Backend.core.config import Settings
from Backend.core.persistence_contracts import (
    ReviewFindingContract,
    assert_thread_ownership,
    build_authorized_thread_id,
)
from Backend.lesson_content import readable_version
from Backend.services.agent_tools import build_course_tools
from Backend.services.course_graph import checkpoint_path, saver_for
from Backend.services.llm_gateway import LLMGateway, LLMGatewayError
from Database.models.all_models import (
    AIRun,
    AssetVersionLink,
    Course,
    GraphCheckpointRef,
    Lesson,
    ReviewResult,
)

PROMPT_VERSION = "assessment-graph-v1"
REVIEWER_PROMPT_VERSION = "assessment-reviewer-v1"
MAX_REVISION_ROUNDS = 2

_GENERIC_WORDS = frozenset({
    "about", "according", "accurately", "another", "answer", "apply", "applying",
    "between", "concept", "concepts", "context", "correct", "course", "describes",
    "following", "ignoring", "lesson", "practical", "principle", "principles",
    "question", "refers", "related", "role", "statement", "strictly", "their",
    "these", "those", "through", "topic", "unrelated", "which", "within",
})
_LEAK_PATTERNS = (
    re.compile(r"\bcorrect\s+answer\s+is\b", re.IGNORECASE),
    re.compile(r"\[answer\s*:", re.IGNORECASE),
    re.compile(r"\(answer\s*:", re.IGNORECASE),
    re.compile(r"\banswer\s*key\s*:", re.IGNORECASE),
)


class AssessmentReviewPayload(BaseModel):
    """Structured LLM review output supplementing deterministic assessment verification."""

    model_config = ConfigDict(extra="forbid")
    approved: bool = True
    findings: list[ReviewFindingContract] = Field(default_factory=list)
    summary: str = Field(default="Assessment review passed.", min_length=5, max_length=1000)


class AssessmentState(TypedDict, total=False):
    source_texts: dict[str, str]
    reviewed_lesson: Optional[dict]
    tool_trace: list[dict]
    package: Optional[dict]
    revision_round: int
    max_revision_rounds: int
    review_decision: Literal["APPROVED", "REVISE", "NEEDS_REVIEW"]
    review_findings: list[dict]
    coverage_metrics: dict
    reviewer_model: str
    ai_runs: list[dict]


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{4,}", text.casefold()) if w not in _GENERIC_WORDS}


def _numeric_tokens(text: str) -> set[str]:
    return set(re.findall(r"\b\d+(?:\.\d+)?%|\b(?:19|20)\d{2}\b|\b\d{2,}\b", text))


class AssessmentGraph:
    """Executes LangGraph `sources -> generator -> reviewer -> (generator | persist)` for a lesson."""

    def __init__(
        self,
        session,
        course: Course,
        lesson: Lesson,
        *,
        concepts: list[ExtractedConcept],
        chunks: list[ExtractedChunk],
        num_questions: Optional[int] = None,
        passing_score: Optional[int] = None,
        gateway: Optional[LLMGateway] = None,
        assessment_pipeline: Optional[object] = None,
        max_revision_rounds: int = MAX_REVISION_ROUNDS,
        fail_on_unresolved: bool = True,
    ):
        self.session = session
        self.course = course
        self.lesson = lesson
        self.course_id = str(course.id)
        self.user_id = str(course.user_id)
        self.lesson_id = str(lesson.id)
        self.concepts = list(concepts)
        self.chunks = list(chunks)
        self.num_questions = num_questions
        self.passing_score = passing_score
        self.gateway = gateway
        self.assessment_pipeline = assessment_pipeline
        self.max_revision_rounds = max(0, int(max_revision_rounds))
        self.fail_on_unresolved = fail_on_unresolved
        self.deadline = time.monotonic() + 180

        execution = str(uuid5(NAMESPACE_URL, f"{self.course_id}:{self.lesson_id}:{time.time_ns()}"))
        thread = build_authorized_thread_id(self.user_id, self.course_id, "assessment_gen", execution)
        self.ref = GraphCheckpointRef(
            thread_id=thread,
            user_id=self.user_id,
            course_id=self.course_id,
            graph_name="assessment_gen",
            checkpoint_db_path=str(checkpoint_path(session) or ":memory:"),
        )
        session.add(self.ref)
        session.flush()
        assert_thread_ownership(self.ref.thread_id, self.user_id, self.course_id)

    def _guard(self, stage: str) -> None:
        course = self.session.get(Course, self.course_id)
        if not course or course.user_id != self.user_id:
            raise PermissionError("Assessment graph owner mismatch")
        if course.status not in {"APPROVED", "GENERATING_ASSETS"}:
            raise ValueError("Course must be in APPROVED status before generating assessments.")
        if time.monotonic() >= self.deadline:
            raise ValueError("Assessment graph time budget exhausted")

    def load_sources(self, state: AssessmentState) -> dict[str, Any]:
        self._guard("sources")
        registry = build_course_tools(
            self.session,
            self.course_id,
            self.user_id,
            guard_fn=self._guard,
            source_excerpt_chars=8000,
        )
        chunk_ids = [str(c.chunk_id) for c in self.chunks]
        source_texts: dict[str, str] = {}
        tool_trace: list[dict[str, Any]] = []
        for offset in range(0, len(chunk_ids), 3):
            batch_ids = chunk_ids[offset : offset + 3]
            raw = registry.by_name["read_sources"].invoke({"chunk_ids": batch_ids})
            parsed = json.loads(raw)
            for item in parsed.get("sources", []):
                source_texts[item["id"]] = item["text"]
            tool_trace.append(
                {
                    "name": "read_sources",
                    "args": {"chunk_ids": batch_ids},
                    "result": {"trust": parsed["trust"], "source_ids": [s["id"] for s in parsed.get("sources", [])]},
                }
            )

        reviewed_payload: Optional[dict[str, Any]] = None
        if readable_version(self.session, self.lesson) is not None:
            raw_les = registry.by_name["read_lesson"].invoke({"lesson_id": self.lesson_id})
            parsed_les = json.loads(raw_les)
            reviewed_payload = parsed_les.get("reviewed_content")
            tool_trace.append(
                {
                    "name": "read_lesson",
                    "args": {"lesson_id": self.lesson_id},
                    "result": {"has_reviewed_content": reviewed_payload is not None},
                }
            )

        return {
            "source_texts": source_texts,
            "reviewed_lesson": reviewed_payload,
            "tool_trace": tool_trace,
            "revision_round": 0,
            "max_revision_rounds": self.max_revision_rounds,
            "review_findings": [],
            "ai_runs": [],
        }

    def _repair_package(
        self,
        package: AssessmentPackageOutput,
        findings: list[dict[str, Any]],
    ) -> AssessmentPackageOutput:
        """Apply deterministic targeted repairs before fallback when LLM revision leaves defects."""
        offline_gw = LLMGateway(settings=Settings(_env_file=None, LLM_ENABLED=False))
        try:
            fallback_quiz = QuizGenerator(llm_gateway=offline_gw)._generate_quiz_fallback(
                lesson_title=self.lesson.title,
                norm_concepts=self.concepts,
                norm_chunks=self.chunks,
                target_q_count=len(package.quiz.questions),
                passing_threshold=package.quiz.passing_score_percentage,
            )
            repaired_qs: list[QuizQuestionSpec] = []
            bad_indices = {
                int(f.get("section_or_item", "").split("#")[-1])
                for f in findings
                if str(f.get("section_or_item", "")).startswith("Question #")
            }
            for idx, q in enumerate(package.quiz.questions, start=1):
                if idx in bad_indices or not bad_indices:
                    repaired_qs.append(fallback_quiz.questions[idx - 1].model_copy(update={"question_number": idx}))
                else:
                    repaired_qs.append(q)

            exercise = package.practical_exercise
            pts = sum(c.points for c in exercise.rubric_criteria)
            if pts != 100 or len(exercise.rubric_criteria) < 2:
                exercise = PracticalExerciseGenerator(llm_gateway=offline_gw)._generate_exercise_fallback(
                    lesson_title=self.lesson.title,
                    learning_objectives=self.lesson.learning_objectives or ["Understand core principles"],
                    norm_concepts=self.concepts,
                    norm_chunks=self.chunks,
                )
        finally:
            offline_gw.close()
        return AssessmentPackageOutput(
            lesson_id=package.lesson_id,
            quiz=QuizSpec(passing_score_percentage=package.quiz.passing_score_percentage, questions=repaired_qs),
            practical_exercise=exercise,
        )

    def generate_assessment(self, state: AssessmentState) -> dict[str, Any]:
        self._guard("generator")
        revision_round = int(state.get("revision_round", 0))
        findings = list(state.get("review_findings") or [])
        ai_runs = list(state.get("ai_runs") or [])

        if self.assessment_pipeline is not None:
            pkg = self.assessment_pipeline.process_lesson_assessment(
                lesson_id=UUID(self.lesson_id),
                lesson_title=self.lesson.title,
                learning_objectives=self.lesson.learning_objectives or ["Understand core principles"],
                concepts=self.concepts,
                chunks=self.chunks,
                num_questions=self.num_questions,
                passing_score=self.passing_score,
                session=self.session,
                persist=False,
            )
            ai_runs.append(
                {
                    "node": "generator",
                    "round": revision_round,
                    "agent_role": "ASSESSMENT_GEN",
                    "provider": "custom-pipeline",
                    "model": "injected-pipeline",
                    "prompt_version": PROMPT_VERSION,
                    "fallback_used": False,
                    "fallback_reason": None,
                    "tool_calls_json": state.get("tool_trace") or [],
                    "status": "SUCCEEDED",
                }
            )
            return {"package": pkg.model_dump(mode="json"), "ai_runs": ai_runs}

        gateway = self.gateway or LLMGateway()
        close_gw = self.gateway is None
        try:
            quiz_gen = QuizGenerator(llm_gateway=gateway)
            ex_gen = PracticalExerciseGenerator(llm_gateway=gateway)
            if revision_round > 0 and findings and not (gateway.settings.LLM_ENABLED and gateway.is_enabled("assessment_gen")):
                prior = AssessmentPackageOutput.model_validate(state["package"])
                pkg = self._repair_package(prior, findings)
                provider, model, fallback = "deterministic", "assessment-repair-policy", True
            else:
                gateway.last_telemetry = None
                prompt_title = self.lesson.title
                if revision_round > 0 and findings:
                    prompt_title = f"{self.lesson.title} (Revise to resolve: {findings[0]['message'][:120]})"
                pipeline = AssessmentGenerationPipeline(quiz_generator=quiz_gen, exercise_generator=ex_gen)
                pkg = pipeline.process_lesson_assessment(
                    lesson_id=UUID(self.lesson_id),
                    lesson_title=prompt_title if gateway.settings.LLM_ENABLED else self.lesson.title,
                    learning_objectives=self.lesson.learning_objectives or ["Understand core principles"],
                    concepts=self.concepts,
                    chunks=self.chunks,
                    num_questions=self.num_questions,
                    passing_score=self.passing_score,
                    session=self.session,
                    persist=False,
                )
                tel = gateway.last_telemetry or {}
                provider = tel.get("provider", "deterministic")
                model = tel.get("model", "assessment-fallback-policy")
                fallback = not bool(tel) or bool(tel.get("fallback_used", False))

            ai_runs.append(
                {
                    "node": "generator",
                    "round": revision_round,
                    "agent_role": "ASSESSMENT_GEN",
                    "provider": provider,
                    "model": model,
                    "prompt_version": PROMPT_VERSION,
                    "fallback_used": fallback,
                    "fallback_reason": (findings[0]["message"] if revision_round > 0 and findings else None),
                    "usage_json": {"model_calls": getattr(gateway, "telemetry_history", [])},
                    "tool_calls_json": state.get("tool_trace") or [],
                    "status": "FALLBACK_SUCCEEDED" if fallback else "SUCCEEDED",
                }
            )
            return {"package": pkg.model_dump(mode="json"), "ai_runs": ai_runs}
        finally:
            if close_gw:
                gateway.close()

    def _deterministic_review(
        self,
        pkg: AssessmentPackageOutput,
        source_texts: dict[str, str],
    ) -> tuple[list[ReviewFindingContract], dict[str, Any]]:
        findings: list[ReviewFindingContract] = []
        valid_chunks = {str(c.chunk_id): c.text_content for c in self.chunks}
        for cid, txt in source_texts.items():
            valid_chunks.setdefault(cid, txt)
        valid_concepts = {str(c.concept_id): c for c in self.concepts}

        all_source_words = _content_words(" ".join(valid_chunks.values()))
        all_source_nums = _numeric_tokens(" ".join(valid_chunks.values()))
        seen_questions: set[str] = set()
        supported_q = 0

        for idx, q in enumerate(pkg.quiz.questions, start=1):
            label = f"Question #{idx}"
            # 1. Answer correctness & format
            if q.correct_answer not in q.options:
                findings.append(
                    ReviewFindingContract(
                        severity="critical",
                        category="answer_correctness",
                        message=f"{label} correct_answer does not match any option.",
                        section_or_item=label,
                    )
                )
            norm_opts = [opt.strip().casefold() for opt in q.options]
            if len(set(norm_opts)) != len(q.options):
                findings.append(
                    ReviewFindingContract(
                        severity="critical",
                        category="answer_correctness",
                        message=f"{label} contains duplicate or ambiguous options.",
                        section_or_item=label,
                    )
                )
            if q.question_type == QuestionType.TRUE_FALSE:
                exp_lower = q.explanation.strip().casefold()
                if (q.correct_answer == "True" and exp_lower.startswith("false")) or (
                    q.correct_answer == "False" and exp_lower.startswith("true")
                ):
                    findings.append(
                        ReviewFindingContract(
                            severity="critical",
                            category="answer_correctness",
                            message=f"{label} explanation contradicts its True/False answer key.",
                            section_or_item=label,
                        )
                    )

            # 2. Answer-leak protection in question stem
            if any(pat.search(q.question_text) for pat in _LEAK_PATTERNS):
                findings.append(
                    ReviewFindingContract(
                        severity="critical",
                        category="leak",
                        message=f"{label} reveals answer-key hints inside the question prompt.",
                        section_or_item=label,
                    )
                )

            # 3. Source support & concept grounding
            chunk_id = str(q.source_chunk_id)
            concept_id = str(q.target_concept_id)
            chunk_text = valid_chunks.get(chunk_id)
            concept_obj = valid_concepts.get(concept_id)
            if chunk_text is None:
                findings.append(
                    ReviewFindingContract(
                        severity="critical",
                        category="unsupported_claim",
                        message=f"{label} references unknown source chunk '{chunk_id}'.",
                        section_or_item=label,
                    )
                )
            elif valid_concepts and concept_obj is None:
                findings.append(
                    ReviewFindingContract(
                        severity="critical",
                        category="unsupported_claim",
                        message=f"{label} references unknown target concept '{concept_id}'.",
                        section_or_item=label,
                    )
                )
            else:
                evidence_words = _content_words(chunk_text)
                if concept_obj is not None:
                    evidence_words |= _content_words(f"{concept_obj.name} {concept_obj.description}")
                q_words = _content_words(q.question_text)
                ans_words = _content_words(f"{q.correct_answer} {q.explanation}")
                q_nums = _numeric_tokens(f"{q.question_text} {q.correct_answer} {q.explanation}")
                bad_nums = q_nums - (_numeric_tokens(chunk_text) | all_source_nums)
                if bad_nums:
                    findings.append(
                        ReviewFindingContract(
                            severity="critical",
                            category="unsupported_claim",
                            message=f"{label} cites numeric facts ({', '.join(sorted(bad_nums))}) absent from lesson sources.",
                            section_or_item=label,
                        )
                    )
                # 4. Question answerability from cited source/concept
                elif len(q_words) >= 3 and not (q_words & (evidence_words | all_source_words)):
                    findings.append(
                        ReviewFindingContract(
                            severity="critical",
                            category="unanswerable_question",
                            message=f"{label} asks about topics absent from the cited lesson source material.",
                            section_or_item=label,
                        )
                    )
                elif q.question_type == QuestionType.MCQ and len(ans_words) >= 2 and not (
                    ans_words & (evidence_words | all_source_words)
                ):
                    findings.append(
                        ReviewFindingContract(
                            severity="critical",
                            category="unanswerable_question",
                            message=f"{label} answer key is not grounded in the cited lesson sources.",
                            section_or_item=label,
                        )
                    )
                else:
                    supported_q += 1

            q_norm = " ".join(q.question_text.casefold().split())
            if q_norm in seen_questions:
                findings.append(
                    ReviewFindingContract(
                        severity="major",
                        category="duplication",
                        message=f"{label} duplicates an earlier question prompt.",
                        section_or_item=label,
                    )
                )
            seen_questions.add(q_norm)

        # 5. Practical exercise rubric validation
        criteria = pkg.practical_exercise.rubric_criteria
        total_pts = sum(c.points for c in criteria)
        if len(criteria) < 2 or total_pts != 100 or any(c.points <= 0 for c in criteria):
            findings.append(
                ReviewFindingContract(
                    severity="critical",
                    category="rubric_quality",
                    message=f"Practical exercise rubric must have >=2 positive criteria summing to 100 points (got {total_pts}).",
                    section_or_item="PracticalExercise",
                )
            )

        metrics = {
            "question_count": len(pkg.quiz.questions),
            "supported_questions": supported_q,
            "rubric_points": total_pts,
            "rubric_criteria_count": len(criteria),
            "passing_score_percentage": pkg.quiz.passing_score_percentage,
        }
        return findings, metrics

    def review_assessment(self, state: AssessmentState) -> dict[str, Any]:
        self._guard("reviewer")
        revision_round = int(state.get("revision_round", 0))
        max_rounds = int(state.get("max_revision_rounds", self.max_revision_rounds))
        pkg = AssessmentPackageOutput.model_validate(state["package"])
        findings, metrics = self._deterministic_review(pkg, state.get("source_texts") or {})

        reviewer_provider = "deterministic"
        reviewer_model = REVIEWER_PROMPT_VERSION
        reviewer_fallback = True
        gateway = self.gateway or LLMGateway()
        close_gw = self.gateway is None
        try:
            if (
                not any(f.severity in {"critical", "major"} for f in findings)
                and self.assessment_pipeline is None
                and gateway.settings.LLM_ENABLED
                and gateway.is_enabled("rubric_eval")
            ):
                prompt = ChatPromptTemplate.from_messages([
                    (
                        "system",
                        "You are the Assessment Reviewer. Verify question answerability, answer correctness, "
                        "source support, absence of answer leaks in question text, and practical rubric clarity.",
                    ),
                    ("human", "{payload}"),
                ]).format_messages(
                    payload=json.dumps({
                        "lesson_title": self.lesson.title,
                        "quiz": pkg.quiz.model_dump(mode="json"),
                        "rubric": [c.model_dump(mode="json") for c in pkg.practical_exercise.rubric_criteria],
                        "sources": {cid: txt[:600] for cid, txt in (state.get("source_texts") or {}).items()},
                    })
                )
                try:
                    gateway.last_telemetry = None
                    sem = gateway.generate_structured(
                        system_prompt=prompt[0].content,
                        user_prompt=prompt[1].content,
                        schema=AssessmentReviewPayload,
                        profile="rubric_eval",
                        max_tokens=1500,
                        use_cache=False,
                    )
                    sem = AssessmentReviewPayload.model_validate(sem)
                    tel = gateway.last_telemetry or {}
                    reviewer_provider = tel.get("provider", "llm")
                    reviewer_model = tel.get("model", reviewer_model)
                    reviewer_fallback = bool(tel.get("fallback_used", False))
                    if not sem.approved:
                        findings.extend(sem.findings)
                except (LLMGatewayError, ValueError) as exc:
                    reviewer_fallback = True
        finally:
            if close_gw:
                gateway.close()

        blocking = [f for f in findings if f.severity in {"critical", "major"}]
        if not blocking:
            decision: Literal["APPROVED", "REVISE", "NEEDS_REVIEW"] = "APPROVED"
        elif revision_round < max_rounds:
            decision = "REVISE"
        else:
            decision = "NEEDS_REVIEW"

        ai_runs = list(state.get("ai_runs") or [])
        ai_runs.append(
            {
                "node": "reviewer",
                "round": revision_round,
                "agent_role": "REVIEWER",
                "provider": reviewer_provider,
                "model": reviewer_model,
                "prompt_version": REVIEWER_PROMPT_VERSION,
                "fallback_used": reviewer_fallback,
                "fallback_reason": (blocking[0].message if blocking else "Deterministic review used" if reviewer_fallback else None),
                "tool_calls_json": [],
                "usage_json": {**metrics, "model_calls": getattr(gateway, "telemetry_history", [])},
                "status": "FAILED" if decision == "NEEDS_REVIEW" else "SUCCEEDED",
            }
        )

        next_round = revision_round + 1 if decision == "REVISE" else revision_round
        return {
            "review_decision": decision,
            "review_findings": [f.model_dump(mode="json") for f in findings],
            "coverage_metrics": metrics,
            "reviewer_model": reviewer_model,
            "revision_round": next_round,
            "ai_runs": ai_runs,
        }

    def persist_assessment(self, state: AssessmentState) -> dict[str, Any]:
        self._guard("persist")
        decision = state.get("review_decision") or "NEEDS_REVIEW"
        findings = list(state.get("review_findings") or [])
        metrics = dict(state.get("coverage_metrics") or {})
        revision_round = int(state.get("revision_round", 0))
        reviewer_model = state.get("reviewer_model") or REVIEWER_PROMPT_VERSION

        ready = readable_version(self.session, self.lesson)
        last_ai_run_id = None
        for idx, run_meta in enumerate(state.get("ai_runs") or []):
            run_id = str(uuid5(NAMESPACE_URL, f"{self.ref.thread_id}:{run_meta['node']}:{run_meta['round']}:{idx}"))
            last_ai_run_id = run_id
            self.session.merge(
                AIRun(
                    id=run_id,
                    course_id=self.course_id,
                    user_id=self.user_id,
                    checkpoint_ref_id=self.ref.id,
                    job_id=self.ref.job_id,
                    lesson_version_id=ready.id if ready else None,
                    agent_role=run_meta["agent_role"],
                    node_name=run_meta["node"],
                    provider=run_meta["provider"],
                    model=run_meta["model"],
                    prompt_version=run_meta["prompt_version"],
                    fallback_used=bool(run_meta["fallback_used"]),
                    fallback_reason=run_meta.get("fallback_reason"),
                    tool_calls_json=run_meta.get("tool_calls_json") or [],
                    usage_json=run_meta.get("usage_json") or {},
                    status=run_meta["status"],
                )
            )

        if decision != "APPROVED":
            self.session.add(
                ReviewResult(
                    course_id=self.course_id,
                    lesson_id=self.lesson_id,
                    lesson_version_id=ready.id if ready else None,
                    target_type="ASSESSMENT",
                    revision_round=revision_round,
                    decision="NEEDS_REVIEW",
                    passed=False,
                    findings_json=findings,
                    coverage_metrics_json=metrics,
                    reviewer_model=reviewer_model,
                    ai_run_id=last_ai_run_id,
                )
            )
            self.ref.status = "REJECTED"
            self.session.commit()
            if self.fail_on_unresolved:
                reason = findings[0]["message"] if findings else "Assessment review failed."
                raise ValueError(f"Assessment review unresolved after {revision_round} revision round(s): {reason}")
            return {"package": None}

        pkg = AssessmentPackageOutput.model_validate(state["package"])
        db_quiz, _ = AssessmentPersistenceService().persist_assessment_package(
            session=self.session,
            package=pkg,
            commit=False,
        )
        self.session.add(
            ReviewResult(
                course_id=self.course_id,
                lesson_id=self.lesson_id,
                lesson_version_id=ready.id if ready else None,
                target_type="ASSESSMENT",
                revision_round=revision_round,
                decision="APPROVED",
                passed=True,
                findings_json=findings,
                coverage_metrics_json=metrics,
                reviewer_model=reviewer_model,
                ai_run_id=last_ai_run_id,
            )
        )
        self.session.add(
            AssetVersionLink(
                course_id=self.course_id,
                lesson_id=self.lesson_id,
                asset_type="QUIZ",
                quiz_id=db_quiz.id,
                lesson_version_id=ready.id if ready else None,
                status="completed",
                is_stale=False,
            )
        )
        self.session.flush()
        return {"package": pkg.model_dump(mode="json")}

    def run(self) -> AssessmentPackageOutput:
        config = {
            "configurable": {"thread_id": self.ref.thread_id},
            "recursion_limit": 12 + self.max_revision_rounds * 4,
        }
        try:
            with saver_for(self.session) as saver:
                builder = StateGraph(AssessmentState)
                builder.add_node("sources", self.load_sources)
                builder.add_node("generator", self.generate_assessment)
                builder.add_node("reviewer", self.review_assessment)
                builder.add_node("persist", self.persist_assessment)
                builder.add_edge(START, "sources")
                builder.add_edge("sources", "generator")
                builder.add_edge("generator", "reviewer")
                builder.add_conditional_edges(
                    "reviewer",
                    lambda s: "generator" if s.get("review_decision") == "REVISE" else "persist",
                )
                builder.add_edge("persist", END)
                graph = builder.compile(checkpointer=saver)
                result = graph.invoke({}, config)
                snapshot = graph.get_state(config)
                self.ref.last_checkpoint_id = snapshot.config["configurable"].get("checkpoint_id")
                self.ref.status = "COMPLETED"
                self.session.flush()
                return AssessmentPackageOutput.model_validate(result["package"])
        except Exception:
            if self.ref.status not in ("REJECTED",):
                self.ref.status = "FAILED"
            raise
