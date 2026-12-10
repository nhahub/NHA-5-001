"""
Eduvance AI - Assessment Database Persistence Service
WBS 5.1 - Relational Storage for Quizzes, Questions & Exercises

Commits generated AssessmentPackageOutput entities into the relational database
tables: quizzes, quiz_questions, and practical_exercises.

Owner: Member 3 (Generative Media and Assessment Engineer)
"""

from typing import Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from Database.models.all_models import Lesson, PracticalExercise, Quiz, QuizQuestion
from .schemas import (
    AssessmentPackageOutput,
    PracticalExerciseSpec,
    QuestionType,
    QuizQuestionSpec,
    QuizSpec,
    RubricCriterionSpec,
)


class AssessmentPersistenceService:
    """
    Manages database transactions for quiz questions and practical exercises.
    """

    def persist_assessment_package(
        self,
        session: Session,
        package: AssessmentPackageOutput,
        commit: bool = True,
    ) -> Tuple[Quiz, PracticalExercise]:
        """
        Persists a complete AssessmentPackageOutput into the database:
        1. Verifies parent Lesson exists.
        2. Clears previous quiz/exercise records if re-generating.
        3. Creates Quiz and QuizQuestion records.
        4. Creates PracticalExercise record.
        5. Flushes/commits transaction and returns created models.
        """
        str_lesson_id = str(package.lesson_id)
        lesson = session.query(Lesson).filter(Lesson.id == str_lesson_id).first()
        if not lesson:
            raise ValueError(f"Lesson with ID '{package.lesson_id}' does not exist in database.")

        # Remove existing quiz and practical exercises for this lesson if re-generating
        session.query(Quiz).filter(Quiz.lesson_id == str_lesson_id).delete(synchronize_session="fetch")
        session.query(PracticalExercise).filter(PracticalExercise.lesson_id == str_lesson_id).delete(synchronize_session="fetch")
        session.flush()

        # 1. Create Quiz
        db_quiz = Quiz(
            id=str(package.quiz.id) if package.quiz.id else None,
            lesson_id=str_lesson_id,
            passing_score=package.quiz.passing_score_percentage,
        )
        session.add(db_quiz)
        session.flush()  # Populates db_quiz.id
        package.quiz.id = UUID(db_quiz.id)

        # 2. Create Quiz Questions
        for q_spec in package.quiz.questions:
            db_question = QuizQuestion(
                id=str(q_spec.id) if q_spec.id else None,
                quiz_id=db_quiz.id,
                question_text=q_spec.question_text,
                question_type=q_spec.question_type.value,
                options=q_spec.options,
                correct_answer=q_spec.correct_answer,
                explanation=q_spec.explanation,
                target_concept_id=str(q_spec.target_concept_id) if q_spec.target_concept_id else None,
                source_chunk_id=str(q_spec.source_chunk_id) if q_spec.source_chunk_id else None,
                sequence_order=q_spec.question_number,
            )
            session.add(db_question)
            session.flush()
            q_spec.id = UUID(db_question.id)

        # 3. Create Practical Exercise
        db_exercise = PracticalExercise(
            id=str(package.practical_exercise.id) if package.practical_exercise.id else None,
            lesson_id=str_lesson_id,
            prompt=package.practical_exercise.prompt,
            deliverable_description=package.practical_exercise.deliverable_description,
            starter_template=package.practical_exercise.starter_template,
            rubric_criteria=[c.model_dump() for c in package.practical_exercise.rubric_criteria],
        )
        session.add(db_exercise)
        session.flush()
        package.practical_exercise.id = UUID(db_exercise.id)

        if commit:
            session.commit()
            session.refresh(db_quiz)
            session.refresh(db_exercise)

        return db_quiz, db_exercise

    def load_assessment_package(
        self,
        session: Session,
        lesson_id: UUID,
    ) -> Optional[AssessmentPackageOutput]:
        """
        Loads and reconstructs an AssessmentPackageOutput (Contract 5) from the database
        for a given lesson.
        """
        str_lesson_id = str(lesson_id)
        db_quiz = session.query(Quiz).filter(Quiz.lesson_id == str_lesson_id).first()
        if not db_quiz:
            return None

        db_questions = (
            session.query(QuizQuestion)
            .filter(QuizQuestion.quiz_id == db_quiz.id)
            .order_by(QuizQuestion.sequence_order.asc())
            .all()
        )

        questions: list[QuizQuestionSpec] = []
        for q in db_questions:
            questions.append(
                QuizQuestionSpec(
                    id=UUID(q.id),
                    question_number=q.sequence_order,
                    question_type=QuestionType(q.question_type),
                    question_text=q.question_text,
                    options=list(q.options) if isinstance(q.options, list) else [],
                    correct_answer=q.correct_answer,
                    explanation=q.explanation,
                    target_concept_id=UUID(q.target_concept_id) if q.target_concept_id else lesson_id,
                    source_chunk_id=UUID(q.source_chunk_id) if q.source_chunk_id else lesson_id,
                )
            )

        quiz_spec = QuizSpec(
            id=UUID(db_quiz.id),
            passing_score_percentage=db_quiz.passing_score,
            questions=questions,
        )

        db_exercise = session.query(PracticalExercise).filter(PracticalExercise.lesson_id == str_lesson_id).first()
        if db_exercise:
            criteria = [
                RubricCriterionSpec(
                    criterion=c["criterion"],
                    points=c["points"],
                    description=c["description"],
                )
                for c in (db_exercise.rubric_criteria or [])
            ]
            exercise_spec = PracticalExerciseSpec(
                id=UUID(db_exercise.id),
                prompt=db_exercise.prompt,
                deliverable_description=db_exercise.deliverable_description,
                starter_template=db_exercise.starter_template,
                rubric_criteria=criteria,
            )
        else:
            exercise_spec = PracticalExerciseSpec(
                prompt=f"Apply the concepts learned in this lesson to solve an applied engineering challenge.",
                deliverable_description="A documented technical implementation artifact and verification report.",
                rubric_criteria=[
                    RubricCriterionSpec(criterion="Core Architectural Implementation", points=50, description="Satisfies objectives"),
                    RubricCriterionSpec(criterion="Verification & Error Handling", points=50, description="Comprehensive error handling"),
                ],
            )

        return AssessmentPackageOutput(
            lesson_id=lesson_id,
            quiz=quiz_spec,
            practical_exercise=exercise_spec,
        )
