"""
Eduvance AI - Learner Event Ingestion Service
WBS 5.2 - Assessment Storage, Scoring & Telemetry Synchronization Engine

Ingests immutable learner telemetry events:
- QUIZ_ATTEMPT: Server-side deterministic grading against ground-truth answers,
  concept mastery calculation, and lesson progress synchronization.
- EXERCISE_SUBMITTED: Practical exercise submission recording and rubric criteria binding.
- VIDEO_WATCHED: Video playback telemetry and completion tracking.
- TUTOR_QUERY: In-scope grounding and tutor interaction audit trail.
- REVISION_CLICKED: Remedial navigation telemetry.

Owner: Member 1 (Project Manager and Backend/Deployment Engineer)
"""

import logging
from typing import Any, Dict, List, Optional, Union
from uuid import UUID

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from AI_Modules.Assessment.schemas import (
    PracticalExerciseEvaluationResult,
    PracticalExerciseSubmission,
    QuestionEvaluation,
    QuizResult,
    RubricCriterionSpec,
)
from Backend.core.progress_schemas import ConceptMasteryItem, LearnerEventCreate
from Backend.services.llm_gateway import LLMGateway, LLMGatewayError

logger = logging.getLogger(__name__)


class _ExerciseRubricEvaluationOutput(BaseModel):
    """Structured LLM rubric evaluation response for practical exercise submissions."""

    estimated_score: int = Field(..., ge=0, le=100)
    overall_assessment: str = Field(..., min_length=15)
    strengths: List[str] = Field(default_factory=list)
    improvements: List[str] = Field(default_factory=list)
from Database.models.all_models import (
    Concept,
    ConceptMastery,
    Course,
    LearnerEvent,
    Lesson,
    LessonProgress,
    Module,
    PracticalExercise,
    Quiz,
    User,
    _utcnow,
)


class EventService:
    """
    Ingests learner interaction telemetry, scores assessments server-side,
    and synchronizes learning progress and concept mastery states.
    """

    PASSING_THRESHOLD = 70.0

    def __init__(self, llm_gateway: Optional[LLMGateway] = None) -> None:
        self.llm_gateway = llm_gateway if llm_gateway is not None else LLMGateway()

    def ingest_event(
        self,
        session: Session,
        user_id: UUID,
        event_data: LearnerEventCreate,
    ) -> LearnerEvent:
        """
        Records an immutable learner event and dispatches progress updates.
        Strictly computes assessment scores server-side.
        """
        str_user_id = str(user_id)
        str_course_id = str(event_data.course_id)
        str_lesson_id = str(event_data.lesson_id) if event_data.lesson_id else None

        # 1. Verify Course and User exist
        course = session.query(Course).filter(Course.id == str_course_id).first()
        if not course:
            raise ValueError(f"Course with ID '{event_data.course_id}' not found.")

        user = session.query(User).filter(User.id == str_user_id).first()
        if not user:
            raise ValueError(f"User with ID '{user_id}' not found.")

        if course.user_id != str_user_id:
            raise ValueError("Course not found")

        event_type = event_data.event_type.upper()
        valid_events = {"VIDEO_WATCHED", "QUIZ_ATTEMPT", "TUTOR_QUERY", "REVISION_CLICKED", "EXERCISE_SUBMITTED"}
        if event_type not in valid_events:
            raise ValueError(f"Unknown event type: {event_type}")

        lesson = None
        if str_lesson_id:
            lesson = (
                session.query(Lesson)
                .join(Module, Lesson.module_id == Module.id)
                .filter(Lesson.id == str_lesson_id, Module.course_id == str_course_id)
                .first()
            )
            if lesson is None:
                raise ValueError("Lesson not found in course")

        # ---------------------------------------------------------
        # Strict Server-Side Evaluation for QUIZ_ATTEMPT
        # ---------------------------------------------------------
        if event_type == "QUIZ_ATTEMPT":
            quiz = session.query(Quiz).filter(Quiz.lesson_id == str_lesson_id).first() if lesson else None
            raw_answers = event_data.payload.get("answers")
            if not quiz or not quiz.questions or not isinstance(raw_answers, dict):
                raise ValueError("A stored quiz and answers keyed by question ID are required")

            seq_to_id = {str(q.sequence_order): q.id for q in quiz.questions}
            seq_int_to_id = {q.sequence_order: q.id for q in quiz.questions}
            id_to_q = {q.id: q for q in quiz.questions}

            answers = {}
            for k, v in raw_answers.items():
                if k in id_to_q:
                    answers[k] = v
                elif str(k) in seq_to_id:
                    answers[seq_to_id[str(k)]] = v
                elif isinstance(k, int) and k in seq_int_to_id:
                    answers[seq_int_to_id[k]] = v
                else:
                    answers[str(k)] = v

            if set(answers) - set(id_to_q.keys()):
                raise ValueError("Unknown question in answers")

            correct = 0
            concept_results = {}
            evaluations = []
            mastered_concepts = set()
            revision_concepts = set()

            for question in sorted(quiz.questions, key=lambda q: q.sequence_order):
                user_ans = answers.get(question.id)
                hit = isinstance(user_ans, str) and user_ans.strip() == question.correct_answer.strip()
                correct += int(hit)
                cid = question.target_concept_id
                if cid:
                    concept = session.get(Concept, cid)
                    if not concept or concept.course_id != str_course_id or cid not in (lesson.target_concept_ids or []):
                        raise ValueError("Quiz concept is outside this lesson")
                    concept_results.setdefault(cid, []).append(int(hit))
                    if hit:
                        mastered_concepts.add(cid)
                    else:
                        revision_concepts.add(cid)

                evaluations.append({
                    "question_id": question.id,
                    "question_number": question.sequence_order,
                    "question_text": question.question_text,
                    "selected_answer": user_ans or "",
                    "correct_answer": question.correct_answer,
                    "is_correct": hit,
                    "explanation": question.explanation,
                    "target_concept_id": cid,
                    "source_chunk_id": question.source_chunk_id,
                })

            total_q = len(quiz.questions)
            score = round(100.0 * correct / total_q, 1) if total_q > 0 else 0.0
            passed = score >= quiz.passing_score
            concept_scores = {
                cid: round(100.0 * sum(values) / len(values), 1)
                for cid, values in concept_results.items()
            }
            fully_mastered = list(mastered_concepts - revision_concepts)
            needs_revision = list(revision_concepts)

            if passed:
                rec_msg = (
                    f"Congratulations! You passed the assessment with a score of {score}% "
                    f"({correct}/{total_q} correct). You have demonstrated solid comprehension "
                    f"of the examined concepts."
                )
            else:
                rec_msg = (
                    f"Assessment score: {score}% ({correct}/{total_q} correct). "
                    f"This is below the required passing threshold of {quiz.passing_score}%. "
                    f"Revision is recommended for {len(needs_revision)} identified concept(s). "
                    f"Please review the corresponding lesson slides and ask the AI Tutor for clarification."
                )

            event_data = event_data.model_copy(update={"payload": {
                "answers": answers,
                "score_percentage": score,
                "passed": passed,
                "passing_score_percentage": quiz.passing_score,
                "total_questions": total_q,
                "correct_count": correct,
                "concept_scores": concept_scores,
                "evaluations": evaluations,
                "mastered_concept_ids": fully_mastered,
                "revision_recommended_concept_ids": needs_revision,
                "recommendation_message": rec_msg,
            }})

        # ---------------------------------------------------------
        # Practical Exercise Submission Validation & Rubric Feedback
        # ---------------------------------------------------------
        elif event_type == "EXERCISE_SUBMITTED":
            exercise = session.query(PracticalExercise).filter(PracticalExercise.lesson_id == str_lesson_id).first() if lesson else None
            if not exercise:
                raise ValueError("No practical exercise found for this lesson")
            sub_text = event_data.payload.get("submission_text", "")
            if not isinstance(sub_text, str) or len(sub_text.strip()) < 10:
                raise ValueError("submission_text must be at least 10 characters")

            clean_submission = sub_text.strip()
            notes_text = event_data.payload.get("notes")
            feedback_msg, eval_details = self._evaluate_exercise_submission(
                exercise=exercise,
                submission_text=clean_submission,
                notes=notes_text if isinstance(notes_text, str) else None,
            )

            event_data = event_data.model_copy(update={"payload": {
                "submission_text": clean_submission,
                "repository_url": event_data.payload.get("repository_url"),
                "notes": notes_text,
                "exercise_id": exercise.id,
                "rubric_criteria": exercise.rubric_criteria,
                "feedback_message": feedback_msg,
                "evaluation_details": eval_details,
            }})

        # 2. Append immutable event to audit log
        db_event = LearnerEvent(
            user_id=str_user_id,
            course_id=str_course_id,
            lesson_id=str_lesson_id,
            event_type=event_type,
            payload=event_data.payload,
            created_at=_utcnow(),
        )
        session.add(db_event)
        session.flush()

        # 3. Synchronize Lesson Progress if event relates to a specific lesson
        if str_lesson_id:
            lesson = session.query(Lesson).filter(Lesson.id == str_lesson_id).first()
            if lesson:
                progress = (
                    session.query(LessonProgress)
                    .filter(
                        LessonProgress.user_id == str_user_id,
                        LessonProgress.lesson_id == str_lesson_id,
                    )
                    .first()
                )
                if not progress:
                    progress = LessonProgress(
                        user_id=str_user_id,
                        lesson_id=str_lesson_id,
                        status="NOT_STARTED",
                        video_completed=False,
                        quiz_completed=False,
                    )
                    session.add(progress)
                    session.flush()

                # Event-specific side-effects
                if event_type == "VIDEO_WATCHED":
                    completed = event_data.payload.get("completed", False)
                    seconds = event_data.payload.get("seconds_watched", event_data.payload.get("duration_watched_seconds", 0))
                    total = event_data.payload.get("total_duration", 1)
                    if completed or (total > 0 and (seconds / total) >= 0.8):
                        progress.video_completed = True
                    if seconds > 0 or completed:
                        if progress.status == "NOT_STARTED":
                            progress.status = "IN_PROGRESS"

                elif event_type == "QUIZ_ATTEMPT":
                    passed = event_data.payload.get("passed", False)
                    if passed:
                        progress.quiz_completed = True

                    # Update Concept Mastery if concept breakdown provided
                    concept_scores = event_data.payload.get("concept_scores", {})
                    for cid, cscore in concept_scores.items():
                        str_cid = str(cid)
                        cm = (
                            session.query(ConceptMastery)
                            .filter(
                                ConceptMastery.user_id == str_user_id,
                                ConceptMastery.concept_id == str_cid,
                            )
                            .first()
                        )
                        score_val = float(cscore)
                        needs_rev = score_val < self.PASSING_THRESHOLD

                        if not cm:
                            cm = ConceptMastery(
                                user_id=str_user_id,
                                concept_id=str_cid,
                                mastery_score=score_val,
                                needs_revision=needs_rev,
                                last_evaluated_at=_utcnow(),
                            )
                            session.add(cm)
                        else:
                            cm.mastery_score = score_val
                            cm.needs_revision = needs_rev
                            cm.last_evaluated_at = _utcnow()

                elif event_type == "EXERCISE_SUBMITTED":
                    if progress.status == "NOT_STARTED":
                        progress.status = "IN_PROGRESS"

                # Update composite completion status
                if progress.video_completed and progress.quiz_completed:
                    progress.status = "COMPLETED"
                elif progress.video_completed or progress.quiz_completed or progress.status != "NOT_STARTED":
                    progress.status = "IN_PROGRESS"

                progress.updated_at = _utcnow()

        session.commit()
        session.refresh(db_event)
        return db_event

    def submit_quiz(
        self,
        session: Session,
        user_id: UUID,
        course_id: UUID,
        lesson_id: UUID,
        answers: Dict[Union[int, str], str],
    ) -> QuizResult:
        """
        Processes learner quiz submission, calculates scores server-side,
        records an immutable LearnerEvent, and returns comprehensive QuizResult.
        """
        event_input = LearnerEventCreate(
            course_id=course_id,
            lesson_id=lesson_id,
            event_type="QUIZ_ATTEMPT",
            payload={"answers": answers},
        )
        created_event = self.ingest_event(session, user_id, event_input)
        payload = created_event.payload or {}

        eval_items = [
            QuestionEvaluation(
                question_number=item["question_number"],
                question_text=item["question_text"],
                selected_answer=item.get("selected_answer", ""),
                correct_answer=item["correct_answer"],
                is_correct=item["is_correct"],
                explanation=item["explanation"],
                target_concept_id=UUID(item["target_concept_id"]) if item.get("target_concept_id") else lesson_id,
                source_chunk_id=UUID(item["source_chunk_id"]) if item.get("source_chunk_id") else lesson_id,
            )
            for item in payload.get("evaluations", [])
        ]

        return QuizResult(
            lesson_id=lesson_id,
            total_questions=payload.get("total_questions", len(eval_items)),
            correct_count=payload.get("correct_count", sum(1 for e in eval_items if e.is_correct)),
            score_percentage=payload.get("score_percentage", 0.0),
            passed=payload.get("passed", False),
            passing_score_percentage=payload.get("passing_score_percentage", 70),
            evaluations=eval_items,
            mastered_concept_ids=[UUID(cid) for cid in payload.get("mastered_concept_ids", [])],
            revision_recommended_concept_ids=[UUID(cid) for cid in payload.get("revision_recommended_concept_ids", [])],
            recommendation_message=payload.get("recommendation_message", ""),
        )

    def get_latest_quiz_result(
        self,
        session: Session,
        user_id: UUID,
        lesson_id: UUID,
    ) -> Optional[QuizResult]:
        """
        Retrieves the latest evaluated quiz attempt result for a learner on a lesson.
        """
        event = (
            session.query(LearnerEvent)
            .filter(
                LearnerEvent.user_id == str(user_id),
                LearnerEvent.lesson_id == str(lesson_id),
                LearnerEvent.event_type == "QUIZ_ATTEMPT",
            )
            .order_by(LearnerEvent.created_at.desc())
            .first()
        )
        if not event or not event.payload:
            return None

        payload = event.payload
        eval_items = [
            QuestionEvaluation(
                question_number=item["question_number"],
                question_text=item["question_text"],
                selected_answer=item.get("selected_answer", ""),
                correct_answer=item["correct_answer"],
                is_correct=item["is_correct"],
                explanation=item["explanation"],
                target_concept_id=UUID(item["target_concept_id"]) if item.get("target_concept_id") else lesson_id,
                source_chunk_id=UUID(item["source_chunk_id"]) if item.get("source_chunk_id") else lesson_id,
            )
            for item in payload.get("evaluations", [])
        ]

        return QuizResult(
            lesson_id=lesson_id,
            total_questions=payload.get("total_questions", len(eval_items)),
            correct_count=payload.get("correct_count", sum(1 for e in eval_items if e.is_correct)),
            score_percentage=payload.get("score_percentage", 0.0),
            passed=payload.get("passed", False),
            passing_score_percentage=payload.get("passing_score_percentage", 70),
            evaluations=eval_items,
            mastered_concept_ids=[UUID(cid) for cid in payload.get("mastered_concept_ids", [])],
            revision_recommended_concept_ids=[UUID(cid) for cid in payload.get("revision_recommended_concept_ids", [])],
            recommendation_message=payload.get("recommendation_message", ""),
        )

    def submit_exercise(
        self,
        session: Session,
        user_id: UUID,
        course_id: UUID,
        lesson_id: UUID,
        submission: PracticalExerciseSubmission,
    ) -> PracticalExerciseEvaluationResult:
        """
        Records an applied practical exercise deliverable into the audit log
        and returns rubric evaluation standards.
        """
        event_input = LearnerEventCreate(
            course_id=course_id,
            lesson_id=lesson_id,
            event_type="EXERCISE_SUBMITTED",
            payload={
                "submission_text": submission.submission_text,
                "repository_url": submission.repository_url,
                "notes": submission.notes,
            },
        )
        created_event = self.ingest_event(session, user_id, event_input)
        payload = created_event.payload or {}

        criteria = [
            RubricCriterionSpec(
                criterion=c["criterion"],
                points=c["points"],
                description=c["description"],
            )
            for c in payload.get("rubric_criteria", [])
        ]

        return PracticalExerciseEvaluationResult(
            lesson_id=lesson_id,
            exercise_id=UUID(payload["exercise_id"]),
            status="SUBMITTED",
            submission_text=payload["submission_text"],
            repository_url=payload.get("repository_url"),
            rubric_criteria=criteria,
            feedback_message=payload.get("feedback_message", "Practical exercise submission received successfully."),
        )

    def get_course_events(
        self,
        session: Session,
        course_id: UUID,
        user_id: Optional[UUID] = None,
        limit: int = 50,
    ) -> List[LearnerEvent]:
        """Queries historical learner event log with multi-user isolation."""
        query = session.query(LearnerEvent).filter(LearnerEvent.course_id == str(course_id))
        if user_id:
            query = query.filter(LearnerEvent.user_id == str(user_id))

        return query.order_by(LearnerEvent.created_at.desc()).limit(limit).all()

    def get_lesson_events(
        self,
        session: Session,
        lesson_id: UUID,
        user_id: Optional[UUID] = None,
        limit: int = 50,
    ) -> List[LearnerEvent]:
        """Queries historical learner event log for a specific lesson."""
        query = session.query(LearnerEvent).filter(LearnerEvent.lesson_id == str(lesson_id))
        if user_id:
            query = query.filter(LearnerEvent.user_id == str(user_id))
        return query.order_by(LearnerEvent.created_at.desc()).limit(limit).all()

    def get_course_mastery(
        self,
        session: Session,
        user_id: UUID,
        course_id: UUID,
    ) -> List[ConceptMasteryItem]:
        """
        Returns concept mastery evaluations for all concepts in the specified course.
        """
        str_user_id = str(user_id)
        str_course_id = str(course_id)

        concepts = (
            session.query(Concept)
            .filter(Concept.course_id == str_course_id)
            .order_by(Concept.name.asc())
            .all()
        )

        items: List[ConceptMasteryItem] = []
        for c in concepts:
            cm = (
                session.query(ConceptMastery)
                .filter(
                    ConceptMastery.user_id == str_user_id,
                    ConceptMastery.concept_id == c.id,
                )
                .first()
            )
            if cm:
                items.append(
                    ConceptMasteryItem(
                        concept_id=UUID(c.id),
                        concept_name=c.name,
                        score_percentage=cm.mastery_score,
                        needs_revision=cm.needs_revision,
                    )
                )
            else:
                items.append(
                    ConceptMasteryItem(
                        concept_id=UUID(c.id),
                        concept_name=c.name,
                        score_percentage=0.0,
                        needs_revision=True,
                    )
                )

        return items

    def _evaluate_exercise_submission(
        self,
        exercise: PracticalExercise,
        submission_text: str,
        notes: Optional[str] = None,
    ) -> tuple[str, Dict[str, Any]]:
        """
        Evaluates a practical exercise submission against its rubric criteria using LLMGateway
        (rubric_eval profile), falling back deterministically when offline or on provider error.
        """
        criteria = exercise.rubric_criteria or []
        criteria_names = [str(c.get("criterion", "")).strip() for c in criteria if isinstance(c, dict)]

        if self.llm_gateway is not None and self.llm_gateway.is_enabled("rubric_eval"):
            try:
                system_prompt = (
                    "You are an expert Technical Grader and Mentor for Eduvance AI. "
                    "Evaluate the learner's practical exercise submission strictly against the exercise prompt, "
                    "deliverable specification, and rubric criteria. Provide an estimated_score (0-100), "
                    "concise overall_assessment, specific strengths, and constructive improvements."
                )
                user_prompt = (
                    f"Exercise Prompt: {exercise.prompt}\n"
                    f"Expected Deliverable: {exercise.deliverable_description}\n"
                    f"Rubric Criteria: {criteria}\n"
                    f"Learner Submission:\n{submission_text[:4000]}\n"
                    f"Learner Notes: {notes or 'None'}"
                )
                llm_eval = self.llm_gateway.generate_structured(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    schema=_ExerciseRubricEvaluationOutput,
                    profile="rubric_eval",
                )
                parts = [
                    f"Estimated Rubric Score: {llm_eval.estimated_score}/100. {llm_eval.overall_assessment}"
                ]
                if llm_eval.strengths:
                    parts.append("Strengths: " + "; ".join(llm_eval.strengths))
                if llm_eval.improvements:
                    parts.append("Suggested Improvements: " + "; ".join(llm_eval.improvements))
                return " ".join(parts), {
                    "source": "llm",
                    "estimated_score": llm_eval.estimated_score,
                    "strengths": llm_eval.strengths,
                    "improvements": llm_eval.improvements,
                }
            except (LLMGatewayError, ValueError) as exc:
                logger.warning("LLM exercise evaluation failed; using deterministic rubric fallback: %s", exc)

        word_count = len(submission_text.split())
        criteria_summary = ", ".join(c for c in criteria_names if c) or "the attached rubric criteria"
        fallback_msg = (
            f"Practical exercise submission received successfully ({word_count} words recorded). "
            f"Review the rubric criteria ({criteria_summary}) for self-evaluation benchmarks."
        )
        return fallback_msg, {
            "source": "deterministic_fallback",
            "word_count": word_count,
            "criteria_count": len(criteria),
        }
