"""
Eduvance AI - Progress & Recommendation Engine
WBS 5.3 - Contract 6 Implementation

Computes overall course completion percentage, summarizes concept mastery scores,
and generates deterministic, prerequisite-aware, explainable remedial revision
recommendations for concepts scoring below the 70% passing threshold.

Fulfills WBS 2.1 Contract 6 (ProgressEvaluationOutput).

Owner: Member 1 (Project Manager and Backend/Deployment Engineer)
"""

from typing import Dict, List, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from Backend.core.progress_schemas import (
    ConceptMasteryItem,
    LessonProgressResponse,
    ProgressEvaluationOutput,
    RecommendationItem,
)
from Database.models.all_models import (
    Concept,
    ConceptMastery,
    Course,
    Lesson,
    LessonProgress,
    Module,
    User,
    _utcnow,
)


class ProgressEngine:
    """
    Evaluates learner course progression and generates remedial recommendations.
    """

    PASSING_THRESHOLD = 70.0

    def evaluate_course_progress(
        self,
        session: Session,
        user_id: UUID,
        course_id: UUID,
    ) -> ProgressEvaluationOutput:
        """
        Evaluates a learner's overall progress across a course and its concepts.

        Returns:
            ProgressEvaluationOutput conforming to Contract 6.
        """
        str_user_id = str(user_id)
        str_course_id = str(course_id)

        # 1. Verify Course and User exist
        course = session.query(Course).filter(Course.id == str_course_id).first()
        if not course:
            raise ValueError(f"Course with ID '{course_id}' not found.")

        user = session.query(User).filter(User.id == str_user_id).first()
        if not user:
            raise ValueError(f"User with ID '{user_id}' not found.")

        # 2. Fetch all modules and lessons for the course
        modules = session.query(Module).filter(Module.course_id == str_course_id).all()
        module_ids = [m.id for m in modules]

        lessons: List[Lesson] = []
        if module_ids:
            lessons = session.query(Lesson).filter(Lesson.module_id.in_(module_ids)).all()

        total_lessons = len(lessons)
        lesson_map = {les.id: les for les in lessons}

        # 3. Compute overall completion percentage
        completed_lessons_count = 0
        if total_lessons > 0:
            lesson_ids = list(lesson_map.keys())
            progress_records = (
                session.query(LessonProgress)
                .filter(
                    LessonProgress.user_id == str_user_id,
                    LessonProgress.lesson_id.in_(lesson_ids),
                )
                .all()
            )
            for pr in progress_records:
                if pr.status == "COMPLETED" or (pr.video_completed and pr.quiz_completed):
                    completed_lessons_count += 1

            completion_percentage = round((completed_lessons_count / total_lessons) * 100.0, 1)
        else:
            completion_percentage = 0.0

        # 4. Evaluate concept mastery summary
        concepts = session.query(Concept).filter(Concept.course_id == str_course_id).all()
        concept_ids = [c.id for c in concepts]

        mastery_records = {}
        if concept_ids:
            records = (
                session.query(ConceptMastery)
                .filter(
                    ConceptMastery.user_id == str_user_id,
                    ConceptMastery.concept_id.in_(concept_ids),
                )
                .all()
            )
            mastery_records = {r.concept_id: r for r in records}

        concept_mastery_summary: List[ConceptMasteryItem] = []
        for concept in concepts:
            cm = mastery_records.get(concept.id)
            if cm:
                score = round(float(cm.mastery_score), 1)
                needs_rev = cm.needs_revision or (score < self.PASSING_THRESHOLD)
            else:
                score = 0.0
                needs_rev = False  # Not attempted yet

            concept_mastery_summary.append(
                ConceptMasteryItem(
                    concept_id=UUID(concept.id),
                    concept_name=concept.name,
                    score_percentage=score,
                    needs_revision=needs_rev,
                )
            )

        # 5. Formulate explainable, prerequisite-aware recommendations
        concept_map = {c.id: c for c in concepts}

        def get_concept_depth(cid: str, visited: Optional[set] = None) -> int:
            if visited is None:
                visited = set()
            if cid in visited:
                return 0  # Safeguard against cycles
            visited.add(cid)
            c = concept_map.get(cid)
            if not c or not c.prerequisite_concept_ids:
                return 0
            depths = []
            for pid in c.prerequisite_concept_ids:
                str_pid = str(pid)
                if str_pid in concept_map:
                    depths.append(get_concept_depth(str_pid, visited.copy()))
            return 1 + max(depths) if depths else 0

        recommendation_candidates = []
        for concept in concepts:
            cm = mastery_records.get(concept.id)
            if not cm:
                continue
            score = round(float(cm.mastery_score), 1)
            needs_rev = cm.needs_revision or (score < self.PASSING_THRESHOLD)
            if not needs_rev:
                continue

            # Find the primary lesson teaching this concept
            target_lesson = None
            for les in lessons:
                concept_ids_in_lesson = les.target_concept_ids or []
                if (
                    concept.id in concept_ids_in_lesson
                    or str(concept.id) in [str(x) for x in concept_ids_in_lesson]
                    or any(concept.name.lower() in str(cid).lower() for cid in concept_ids_in_lesson)
                ):
                    target_lesson = les
                    break

            if not target_lesson and lessons:
                target_lesson = lessons[0]

            if target_lesson:
                # Check if this concept is a prerequisite for other concepts in the course
                is_prereq_for_others = any(
                    str(concept.id) in [str(p) for p in (other.prerequisite_concept_ids or [])]
                    for other in concepts
                )
                if is_prereq_for_others:
                    reason = (
                        f"Foundational revision recommended: Your latest assessment score for '{concept.name}' was {score}%, "
                        f"which is below the {int(self.PASSING_THRESHOLD)}% proficiency threshold. Because '{concept.name}' is a prerequisite "
                        f"for subsequent topics, mastering '{target_lesson.title}' is essential before advancing."
                    )
                else:
                    reason = (
                        f"Remedial revision recommended: Your latest assessment score for '{concept.name}' was {score}%, "
                        f"which is below the {int(self.PASSING_THRESHOLD)}% proficiency threshold. Reviewing '{target_lesson.title}' "
                        f"will reinforce core mechanisms, definitions, and operational workflows."
                    )

                depth = get_concept_depth(concept.id)
                item = RecommendationItem(
                    lesson_id=UUID(target_lesson.id),
                    lesson_title=target_lesson.title,
                    trigger_concept=concept.name,
                    trigger_quiz_score=score,
                    reason=reason,
                )
                recommendation_candidates.append((depth, score, concept.name, item))

        # Sort recommendations:
        # 1. Prerequisite depth first (foundations first)
        # 2. Score ascending (lowest score = highest severity)
        # 3. Concept name (deterministic tie-breaker)
        recommendation_candidates.sort(key=lambda x: (x[0], x[1], x[2]))
        recommendations = [cand[3] for cand in recommendation_candidates]

        return ProgressEvaluationOutput(
            user_id=user_id,
            course_id=course_id,
            overall_completion_percentage=completion_percentage,
            concept_mastery_summary=concept_mastery_summary,
            recommendations=recommendations,
        )

    def get_lesson_progress(
        self,
        session: Session,
        user_id: UUID,
        lesson_id: UUID,
    ) -> Optional[LessonProgressResponse]:
        """
        Retrieves the progress record for a single lesson.
        If the lesson exists in the database but has no record yet, returns NOT_STARTED.
        If the lesson does not exist, returns None.
        """
        str_user_id = str(user_id)
        str_lesson_id = str(lesson_id)

        lesson = session.query(Lesson).filter(Lesson.id == str_lesson_id).first()
        if not lesson:
            return None

        pr = (
            session.query(LessonProgress)
            .filter(
                LessonProgress.user_id == str_user_id,
                LessonProgress.lesson_id == str_lesson_id,
            )
            .first()
        )

        if pr:
            return LessonProgressResponse(
                lesson_id=UUID(pr.lesson_id),
                status=pr.status,
                video_completed=bool(pr.video_completed),
                quiz_completed=bool(pr.quiz_completed),
                updated_at=pr.updated_at,
            )
        else:
            return LessonProgressResponse(
                lesson_id=UUID(lesson.id),
                status="NOT_STARTED",
                video_completed=False,
                quiz_completed=False,
                updated_at=_utcnow(),
            )

    def get_course_lessons_progress(
        self,
        session: Session,
        user_id: UUID,
        course_id: UUID,
    ) -> List[LessonProgressResponse]:
        """
        Retrieves progress statuses for all lessons in the course,
        ordered by module and lesson sequence order.
        """
        str_user_id = str(user_id)
        str_course_id = str(course_id)

        course = session.query(Course).filter(Course.id == str_course_id).first()
        if not course:
            raise ValueError(f"Course with ID '{course_id}' not found.")

        modules = (
            session.query(Module)
            .filter(Module.course_id == str_course_id)
            .order_by(Module.sequence_order)
            .all()
        )
        module_ids = [m.id for m in modules]

        if not module_ids:
            return []

        lessons = (
            session.query(Lesson)
            .filter(Lesson.module_id.in_(module_ids))
            .order_by(Lesson.sequence_order)
            .all()
        )

        lesson_ids = [les.id for les in lessons]
        progress_records = {}
        if lesson_ids:
            prs = (
                session.query(LessonProgress)
                .filter(
                    LessonProgress.user_id == str_user_id,
                    LessonProgress.lesson_id.in_(lesson_ids),
                )
                .all()
            )
            progress_records = {pr.lesson_id: pr for pr in prs}

        results = []
        now = _utcnow()
        for les in lessons:
            pr = progress_records.get(les.id)
            if pr:
                results.append(
                    LessonProgressResponse(
                        lesson_id=UUID(pr.lesson_id),
                        status=pr.status,
                        video_completed=bool(pr.video_completed),
                        quiz_completed=bool(pr.quiz_completed),
                        updated_at=pr.updated_at,
                    )
                )
            else:
                results.append(
                    LessonProgressResponse(
                        lesson_id=UUID(les.id),
                        status="NOT_STARTED",
                        video_completed=False,
                        quiz_completed=False,
                        updated_at=now,
                    )
                )
        return results

    def get_recommendations(
        self,
        session: Session,
        user_id: UUID,
        course_id: UUID,
    ) -> List[RecommendationItem]:
        """
        Evaluates course progress and returns deterministic,
        prerequisite-aware remedial revision recommendations.
        """
        eval_output = self.evaluate_course_progress(
            session=session,
            user_id=user_id,
            course_id=course_id,
        )
        return eval_output.recommendations
