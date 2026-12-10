"""
Eduvance AI - Practical Exercise Generation Engine
WBS 5.1 / Update Plan Task P1.6 - LLM-Upgraded Hands-on Challenge & Rubric Synthesis

Generates domain-adaptive practical assignments with problem prompts, deliverable
specifications, tailored starter templates, and balanced 100-point rubrics via
LLMGateway (assessment_gen profile), with domain-neutral deterministic fallback.

Fulfills WBS 2.1 Contract 5 (AssessmentPackageOutput.practical_exercise).

Owner: Member 3 (Generative Media and Assessment Engineer)
"""

import logging
import re
from typing import Any, Dict, List, Optional, Union
from uuid import UUID

from AI_Modules.Extraction.schemas import ExtractedChunk, ExtractedConcept
from Backend.services.llm_gateway import LLMGateway, LLMGatewayError
from .schemas import PracticalExerciseSpec, RubricCriterionSpec

logger = logging.getLogger(__name__)


class PracticalExerciseGenerator:
    """
    Generates applied hands-on exercises and grading rubrics for a lesson.
    """

    def __init__(self, llm_gateway: Optional[LLMGateway] = None):
        self.llm_gateway = llm_gateway if llm_gateway is not None else LLMGateway()

    def generate_exercise(
        self,
        lesson_id: UUID,
        lesson_title: str,
        learning_objectives: List[str],
        concepts: List[Union[ExtractedConcept, Dict[str, Any]]],
        chunks: List[Union[ExtractedChunk, Dict[str, Any]]],
    ) -> PracticalExerciseSpec:
        """
        Synthesizes a complete PracticalExerciseSpec aligned with lesson concepts and Bloom's objectives.
        """
        norm_concepts = [c if isinstance(c, ExtractedConcept) else ExtractedConcept.model_validate(c) for c in concepts]
        norm_chunks = [c if isinstance(c, ExtractedChunk) else ExtractedChunk.model_validate(c) for c in chunks]

        if self.llm_gateway is not None and self.llm_gateway.is_enabled("assessment_gen"):
            try:
                return self._generate_exercise_via_llm(
                    lesson_id=lesson_id,
                    lesson_title=lesson_title,
                    learning_objectives=learning_objectives,
                    concepts=norm_concepts,
                    chunks=norm_chunks,
                )
            except (LLMGatewayError, ValueError) as exc:
                logger.warning("LLM practical exercise generation failed; using domain-neutral fallback: %s", exc)

        return self._generate_exercise_fallback(
            lesson_title=lesson_title,
            learning_objectives=learning_objectives,
            norm_concepts=norm_concepts,
        )

    def _generate_exercise_via_llm(
        self,
        lesson_id: UUID,
        lesson_title: str,
        learning_objectives: List[str],
        concepts: List[ExtractedConcept],
        chunks: List[ExtractedChunk],
    ) -> PracticalExerciseSpec:
        """Generates a domain-adaptive PracticalExerciseSpec via LLMGateway."""
        concept_payload = [{"name": c.name, "description": c.description} for c in concepts]
        chunk_excerpts = [ch.text_content[:700] for ch in chunks[:5]]

        system_prompt = (
            "You are an expert Curriculum and Lab Designer for Eduvance AI. "
            "Design a realistic, domain-adaptive hands-on practical exercise tailored directly to the "
            "lesson's domain, concepts, and learning objectives. Provide: a clear scenario prompt, "
            "deliverable description, a helpful starter_template tailored to the task, and "
            "at least 2 rubric_criteria whose points sum to EXACTLY 100."
        )
        user_prompt = (
            f"lesson_id: {lesson_id}\n"
            f"lesson_title: {lesson_title}\n"
            f"learning_objectives: {learning_objectives}\n"
            f"concepts: {concept_payload}\n"
            f"source_excerpts: {chunk_excerpts}"
        )

        def _validate_exercise(spec: PracticalExerciseSpec) -> PracticalExerciseSpec:
            total_points = sum(item.points for item in spec.rubric_criteria)
            if total_points != 100:
                raise ValueError(f"Rubric criteria points must sum to 100, got {total_points}")
            if not spec.starter_template or not spec.starter_template.strip():
                raise ValueError("starter_template must be non-empty")
            return spec

        return self.llm_gateway.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            schema=PracticalExerciseSpec,
            profile="assessment_gen",
            validator=_validate_exercise,
        )

    def _generate_exercise_fallback(
        self,
        lesson_title: str,
        learning_objectives: List[str],
        norm_concepts: List[ExtractedConcept],
    ) -> PracticalExerciseSpec:
        """Domain-neutral deterministic practical exercise fallback."""
        top_concept = norm_concepts[0].name if norm_concepts else "Core Methodology"
        second_concept = norm_concepts[1].name if len(norm_concepts) > 1 else "Applied Analysis"
        primary_objective = learning_objectives[0] if learning_objectives else f"Apply {top_concept} principles"

        slug = re.sub(r"[^a-z0-9]+", "_", lesson_title.lower()).strip("_") or "lesson_exercise"

        prompt = (
            f"Design and implement an applied solution for '{lesson_title}' that integrates "
            f"{top_concept} and {second_concept}. Your work should directly demonstrate the learning objective: "
            f"'{primary_objective}', including clear reasoning, edge-case handling, and verifiable outputs."
        )

        deliverable_description = (
            f"A structured practical submission combining an implementation or analytical artifact for "
            f"{top_concept}, step-by-step documentation referencing lesson concepts, and validation test cases."
        )

        starter_template = (
            f"# =============================================================================\n"
            f"# Eduvance AI Practical Exercise: {lesson_title}\n"
            f"# Focus: Apply {top_concept} and {second_concept}\n"
            f"# =============================================================================\n\n"
            f"def prepare_inputs():\n"
            f"    \"\"\"Define initial problem parameters and domain inputs for {top_concept}.\"\"\"\n"
            f"    # TODO: Populate parameters relevant to {lesson_title}\n"
            f"    return {{\n"
            f"        'topic': '{slug}',\n"
            f"        'primary_concept': '{top_concept}',\n"
            f"        'secondary_concept': '{second_concept}',\n"
            f"    }}\n\n"
            f"def solve_exercise(inputs: dict) -> dict:\n"
            f"    \"\"\"Implement core solution logic demonstrating {primary_objective}.\"\"\"\n"
            f"    # TODO: Implement logic integrating {top_concept} and {second_concept}\n"
            f"    return {{'status': 'completed', 'inputs': inputs}}\n\n"
            f"if __name__ == '__main__':\n"
            f"    data = prepare_inputs()\n"
            f"    output = solve_exercise(data)\n"
            f"    print(f'Exercise output: {{output}}')\n"
        )

        rubric_criteria = [
            RubricCriterionSpec(
                criterion=f"Application of {top_concept}",
                points=40,
                description=(
                    f"Submission accurately applies {top_concept} and fulfills core technical and "
                    f"conceptual expectations of {lesson_title}."
                ),
            ),
            RubricCriterionSpec(
                criterion=f"Integration & Verification ({second_concept})",
                points=35,
                description=(
                    f"Solution effectively incorporates {second_concept}, validates edge cases, "
                    f"and produces clear, reproducible results."
                ),
            ),
            RubricCriterionSpec(
                criterion="Clarity & Objective Alignment",
                points=25,
                description=(
                    f"Documentation and annotations clearly connect each step back to "
                    f"'{primary_objective}'."
                ),
            ),
        ]

        return PracticalExerciseSpec(
            prompt=prompt,
            deliverable_description=deliverable_description,
            starter_template=starter_template,
            rubric_criteria=rubric_criteria,
        )
