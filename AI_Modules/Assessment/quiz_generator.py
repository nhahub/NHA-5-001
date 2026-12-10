"""
Eduvance AI - Grounded Quiz Generation Engine
WBS 5.1 / Update Plan Task P1.6 - LLM-Upgraded Assessment Synthesis

Synthesizes 4 to 8 domain-adaptive assessment questions (MCQs and True/False)
strictly grounded in target concepts and source document chunks via LLMGateway
(assessment_gen profile: Mistral primary -> OpenRouter -> Gemini -> Ollama),
with a domain-neutral deterministic fallback when offline or unavailable.

Fulfills WBS 2.1 Contract 5 (AssessmentPackageOutput.quiz).

Owner: Member 3 (Generative Media and Assessment Engineer)
"""

import logging
import random
from typing import Any, Dict, List, Optional, Union
from uuid import UUID

from AI_Modules.Extraction.schemas import ExtractedChunk, ExtractedConcept
from Backend.services.llm_gateway import LLMGateway, LLMGatewayError
from .schemas import QuestionType, QuizQuestionSpec, QuizSpec

logger = logging.getLogger(__name__)


class QuizGenerator:
    """
    Generates structured, domain-adaptive, source-grounded quizzes conforming to Contract 5.
    """

    def __init__(
        self,
        default_question_count: int = 5,
        default_passing_score: int = 70,
        llm_gateway: Optional[LLMGateway] = None,
        rng: Optional[random.Random] = None,
    ):
        self.default_question_count = max(4, min(8, default_question_count))
        self.default_passing_score = default_passing_score
        self.llm_gateway = llm_gateway if llm_gateway is not None else LLMGateway()
        self._rng = rng or random.Random()

    def generate_quiz(
        self,
        lesson_id: UUID,
        lesson_title: str,
        concepts: List[Union[ExtractedConcept, Dict[str, Any]]],
        chunks: List[Union[ExtractedChunk, Dict[str, Any]]],
        num_questions: Optional[int] = None,
        passing_score: Optional[int] = None,
    ) -> QuizSpec:
        """
        Synthesizes a complete QuizSpec with 4 to 8 questions grounded in lesson concepts and chunks.
        """
        if not chunks:
            raise ValueError("Cannot generate quiz: No source chunks provided for citation grounding.")

        norm_chunks = [c if isinstance(c, ExtractedChunk) else ExtractedChunk.model_validate(c) for c in chunks]
        norm_concepts = [c if isinstance(c, ExtractedConcept) else ExtractedConcept.model_validate(c) for c in concepts]

        target_q_count = num_questions or self.default_question_count
        target_q_count = max(4, min(8, target_q_count))
        passing_threshold = passing_score or self.default_passing_score

        if self.llm_gateway is not None and self.llm_gateway.is_enabled("assessment_gen"):
            try:
                return self._generate_quiz_via_llm(
                    lesson_id=lesson_id,
                    lesson_title=lesson_title,
                    concepts=norm_concepts,
                    chunks=norm_chunks,
                    target_q_count=target_q_count,
                    passing_threshold=passing_threshold,
                )
            except (LLMGatewayError, ValueError) as exc:
                logger.warning("LLM quiz generation failed; using domain-neutral fallback: %s", exc)

        return self._generate_quiz_fallback(
            lesson_title=lesson_title,
            norm_concepts=norm_concepts,
            norm_chunks=norm_chunks,
            target_q_count=target_q_count,
            passing_threshold=passing_threshold,
        )

    def _generate_quiz_via_llm(
        self,
        lesson_id: UUID,
        lesson_title: str,
        concepts: List[ExtractedConcept],
        chunks: List[ExtractedChunk],
        target_q_count: int,
        passing_threshold: int,
    ) -> QuizSpec:
        """Generates a grounded QuizSpec using LLMGateway (assessment_gen profile)."""
        concept_payload = [
            {
                "concept_id": str(c.concept_id),
                "name": c.name,
                "description": c.description,
                "difficulty": c.difficulty.value,
            }
            for c in concepts
        ]
        chunk_payload = [
            {
                "chunk_id": str(ch.chunk_id),
                "page_number": ch.page_number,
                "text_content": ch.text_content[:900],
            }
            for ch in chunks[:6]
        ]

        system_prompt = (
            "You are an expert Assessment Designer for Eduvance AI. "
            "Generate high-quality, domain-adaptive assessment questions strictly grounded in the lesson source excerpts. "
            f"Produce EXACTLY {target_q_count} questions mixing MCQ (4 plausible, distinct options matching the lesson domain) "
            "and TRUE_FALSE (options strictly ['True', 'False'], balanced between True and False statements). "
            "Include at least 1 MCQ and 1 TRUE_FALSE question. "
            "Every question MUST cite a valid target_concept_id and source_chunk_id from the input, "
            "include a clear explanation, and set passing_score_percentage as requested."
        )
        user_prompt = (
            f"lesson_id: {lesson_id}\n"
            f"lesson_title: {lesson_title}\n"
            f"num_questions: {target_q_count}\n"
            f"passing_score_percentage: {passing_threshold}\n"
            f"concepts: {concept_payload}\n"
            f"source_chunks: {chunk_payload}"
        )

        valid_chunk_ids = {ch.chunk_id for ch in chunks}
        valid_concept_ids = {c.concept_id for c in concepts}

        def _validate_quiz(spec: QuizSpec) -> QuizSpec:
            if len(spec.questions) != target_q_count:
                raise ValueError(f"Expected {target_q_count} questions, received {len(spec.questions)}")

            validated_questions: List[QuizQuestionSpec] = []
            types_seen = set()
            for idx, q in enumerate(spec.questions, start=1):
                if q.source_chunk_id not in valid_chunk_ids:
                    raise ValueError(f"Unknown source_chunk_id in question {idx}: {q.source_chunk_id}")
                if valid_concept_ids and q.target_concept_id not in valid_concept_ids:
                    raise ValueError(f"Unknown target_concept_id in question {idx}: {q.target_concept_id}")
                if not valid_concept_ids and q.target_concept_id not in valid_chunk_ids:
                    raise ValueError(f"Invalid target_concept_id when no concepts exist: {q.target_concept_id}")

                updated_options = list(q.options)
                if q.question_type == QuestionType.MCQ:
                    if len(updated_options) != 4 or len(set(updated_options)) != 4:
                        raise ValueError(f"MCQ question {idx} must have 4 distinct options")
                    self._rng.shuffle(updated_options)
                else:
                    if updated_options != ["True", "False"]:
                        raise ValueError(f"TRUE_FALSE question {idx} must use ['True', 'False']")

                types_seen.add(q.question_type)
                validated_questions.append(
                    q.model_copy(update={"question_number": idx, "options": updated_options})
                )

            if target_q_count >= 4 and len(types_seen) < 2:
                raise ValueError("Quiz must include both MCQ and TRUE_FALSE question types")

            return QuizSpec(
                passing_score_percentage=passing_threshold,
                questions=validated_questions,
            )

        return self.llm_gateway.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema=QuizSpec,
            profile="assessment_gen",
            validator=_validate_quiz,
        )

    def _generate_quiz_fallback(
        self,
        lesson_title: str,
        norm_concepts: List[ExtractedConcept],
        norm_chunks: List[ExtractedChunk],
        target_q_count: int,
        passing_threshold: int,
    ) -> QuizSpec:
        """Domain-neutral deterministic quiz generation fallback."""
        questions: List[QuizQuestionSpec] = []
        concept_idx = 0
        chunk_idx = 0

        seen_prompts: set[str] = set()
        for q_num in range(1, target_q_count + 1):
            concept = norm_concepts[concept_idx % len(norm_concepts)] if norm_concepts else None
            chunk = norm_chunks[chunk_idx % len(norm_chunks)]

            c_name = concept.name if concept else f"Topic {q_num} in {lesson_title}"
            c_desc = concept.description if concept else chunk.text_content[:120]
            clean_desc = c_desc.strip().rstrip(".")
            desc_lower = clean_desc[0].lower() + clean_desc[1:] if clean_desc else c_name

            # Alternate between MCQ and TRUE_FALSE
            if q_num % 3 == 0 or (target_q_count >= 6 and q_num % 2 == 0):
                is_true = bool(self._rng.randint(0, 1))
                if is_true:
                    tf_templates = [
                        f"In the context of {lesson_title}, {c_name} involves {desc_lower}.",
                        f"As documented on page {chunk.page_number}, {c_name} addresses {desc_lower}.",
                        f"A core focus of {c_name} in {lesson_title} is {desc_lower}.",
                    ]
                    q_text = tf_templates[(q_num - 1) % len(tf_templates)]
                    correct_ans = "True"
                    explanation = (
                        f"True. As explained in {lesson_title}, {c_name} directly covers {clean_desc}."
                    )
                else:
                    tf_templates = [
                        (
                            f"Within {lesson_title}, applying {c_name} requires ignoring all source principles "
                            f"and skipping result verification."
                        ),
                        (
                            f"According to {lesson_title}, {c_name} prohibits checking source evidence "
                            f"from page {chunk.page_number}."
                        ),
                        (
                            f"When working with {c_name}, learners should disregard {lesson_title} "
                            f"objectives completely."
                        ),
                    ]
                    q_text = tf_templates[(q_num - 1) % len(tf_templates)]
                    correct_ans = "False"
                    explanation = (
                        f"False. Accurate application of {c_name} in {lesson_title} depends on its core "
                        f"principles ({clean_desc}) and verifying expected outcomes."
                    )
                if q_text.casefold() in seen_prompts:
                    q_text = f"(Item {q_num}) {q_text}"
                seen_prompts.add(q_text.casefold())

                questions.append(
                    QuizQuestionSpec(
                        question_number=q_num,
                        question_type=QuestionType.TRUE_FALSE,
                        question_text=q_text,
                        options=["True", "False"],
                        correct_answer=correct_ans,
                        explanation=explanation,
                        target_concept_id=concept.concept_id if concept else chunk.chunk_id,
                        source_chunk_id=chunk.chunk_id,
                    )
                )
            else:
                sibling = (
                    norm_concepts[(concept_idx + 1) % len(norm_concepts)].name
                    if len(norm_concepts) > 1
                    else None
                )
                correct_option = f"It addresses {desc_lower}."
                distractor_1 = (
                    f"It refers exclusively to {sibling}, with no relation to {c_name}."
                    if sibling and sibling != c_name
                    else f"It focuses strictly on unrelated manual formatting outside {lesson_title}."
                )
                distractor_2 = f"It treats {c_name} as a decorative label without conceptual significance."
                distractor_3 = f"It prevents {c_name} from being applied to practical scenarios in {lesson_title}."

                options = [correct_option, distractor_1, distractor_2, distractor_3]
                self._rng.shuffle(options)
                mcq_templates = [
                    f"Which statement accurately describes the role of {c_name} in {lesson_title}?",
                    f"Based on page {chunk.page_number} of the source text, what best defines {c_name}?",
                    f"How is {c_name} applied within {lesson_title}?",
                    f"Which option correctly captures a verified property of {c_name} in {lesson_title}?",
                    f"When analyzing {c_name} in {lesson_title}, which description matches the source?",
                ]
                q_text = mcq_templates[(q_num - 1) % len(mcq_templates)]
                if q_text.casefold() in seen_prompts:
                    q_text = f"Question {q_num}: {q_text}"
                seen_prompts.add(q_text.casefold())
                explanation = (
                    f"Correct: {c_name} addresses {clean_desc}. "
                    f"The distractors either conflate unrelated topics or misrepresent its conceptual role."
                )

                questions.append(
                    QuizQuestionSpec(
                        question_number=q_num,
                        question_type=QuestionType.MCQ,
                        question_text=q_text,
                        options=options,
                        correct_answer=correct_option,
                        explanation=explanation,
                        target_concept_id=concept.concept_id if concept else chunk.chunk_id,
                        source_chunk_id=chunk.chunk_id,
                    )
                )

            concept_idx += 1
            chunk_idx += 1

        return QuizSpec(
            passing_score_percentage=passing_threshold,
            questions=questions,
        )
