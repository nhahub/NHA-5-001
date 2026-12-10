"""
Eduvance AI - Course Design Database Persistence Service
WBS 3.3 - Course Entity Persistence & Instructor Review Workflows

Persists generated curriculum structures (Module, Lesson) into the relational
database, manages course status transitions, and supports instructor modifications
prior to final course approval.

Owner: Member 2 (Content and RAG Engineer)
"""

from typing import List, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from Database.models.all_models import Course, Lesson, Module
from .schemas import CourseDesignOutput, LessonDesign, LessonUpdate, ModuleDesign, ModuleUpdate


class CourseDesignPersistenceService:
    """
    Manages database transactions for course design entities, status lifecycles,
    and instructor editing interactions.
    """

    def persist_course_design(
        self,
        session: Session,
        course_id: UUID,
        design: CourseDesignOutput,
        update_course_metadata: bool = True,
        commit: bool = True,
        final_status: str = "APPROVED",
    ) -> List[Module]:
        """
        Persists a complete CourseDesignOutput into the database:
        1. Verifies parent Course exists.
        2. Clears any existing draft modules/lessons (if re-generating).
        3. Creates Module and Lesson records with sequence orders and JSON arrays.
        4. Transitions Course status to PENDING_APPROVAL.

        Returns:
            List of created SQLAlchemy Module model instances.
        """
        str_course_id = str(course_id)
        course = session.query(Course).filter(Course.id == str_course_id).first()
        if not course:
            raise ValueError(f"Course with ID '{course_id}' does not exist.")

        # Update course metadata if requested
        if update_course_metadata:
            course.title = design.course_title
            course.description = design.description

        # ID-preserving upsert/diff so re-persisting or reordering an outline keeps
        # existing module/lesson UUIDs and preserves attached videos, quizzes, and progress.
        existing_modules = {
            mod.id: mod
            for mod in session.query(Module).filter(Module.course_id == str_course_id).all()
        }
        existing_lessons = {
            lesson.id: lesson
            for mod in existing_modules.values()
            for lesson in mod.lessons
        }

        incoming_module_ids: set[str] = set()
        incoming_lesson_ids: set[str] = set()
        persisted_modules: List[Module] = []
        module_pairs: List[tuple] = []

        for mod_design in design.modules:
            mod_id = str(mod_design.id) if getattr(mod_design, "id", None) else None
            if mod_id:
                if mod_id in incoming_module_ids:
                    raise ValueError(f"Duplicate module ID '{mod_id}' in course design.")
                incoming_module_ids.add(mod_id)

            if mod_id and mod_id in existing_modules:
                db_module = existing_modules[mod_id]
                db_module.title = mod_design.title
                db_module.sequence_order = mod_design.module_sequence
                db_module.description = mod_design.description
            else:
                if mod_id and session.get(Module, mod_id) is not None:
                    raise ValueError(f"Module ID '{mod_id}' belongs to another course.")
                mod_kwargs = {
                    "course_id": str_course_id,
                    "title": mod_design.title,
                    "sequence_order": mod_design.module_sequence,
                    "description": mod_design.description,
                }
                if mod_id:
                    mod_kwargs["id"] = mod_id
                db_module = Module(**mod_kwargs)
                session.add(db_module)
                session.flush()
                incoming_module_ids.add(db_module.id)

            persisted_modules.append(db_module)
            module_pairs.append((mod_design, db_module))

        for mod_design, db_module in module_pairs:
            for les_design in mod_design.lessons:
                les_id = str(les_design.id) if getattr(les_design, "id", None) else None
                if les_id:
                    if les_id in incoming_lesson_ids:
                        raise ValueError(f"Duplicate lesson ID '{les_id}' in course design.")
                    incoming_lesson_ids.add(les_id)

                target_concept_ids = [str(cid) for cid in les_design.target_concept_ids]
                source_chunk_ids = [str(cid) for cid in les_design.source_chunk_ids]

                if les_id and les_id in existing_lessons:
                    db_lesson = existing_lessons[les_id]
                    if db_lesson.module_id != db_module.id:
                        # Update ORM relationship before orphan cleanup so cross-module
                        # moves are not cascade-deleted when an emptied module is removed.
                        db_lesson.module = db_module
                    db_lesson.title = les_design.title
                    db_lesson.sequence_order = les_design.lesson_sequence
                    db_lesson.estimated_minutes = les_design.estimated_minutes
                    db_lesson.learning_objectives = les_design.learning_objectives
                    db_lesson.target_concept_ids = target_concept_ids
                    db_lesson.source_chunk_ids = source_chunk_ids
                else:
                    if les_id and session.get(Lesson, les_id) is not None:
                        raise ValueError(f"Lesson ID '{les_id}' belongs to another course.")
                    les_kwargs = {
                        "module_id": db_module.id,
                        "title": les_design.title,
                        "sequence_order": les_design.lesson_sequence,
                        "estimated_minutes": les_design.estimated_minutes,
                        "learning_objectives": les_design.learning_objectives,
                        "target_concept_ids": target_concept_ids,
                        "source_chunk_ids": source_chunk_ids,
                    }
                    if les_id:
                        les_kwargs["id"] = les_id
                    db_lesson = Lesson(**les_kwargs)
                    session.add(db_lesson)
                    session.flush()
                    incoming_lesson_ids.add(db_lesson.id)

        session.flush()

        for old_lesson in list(existing_lessons.values()):
            if old_lesson.id not in incoming_lesson_ids:
                session.delete(old_lesson)
        session.flush()

        for old_module in list(existing_modules.values()):
            if old_module.id not in incoming_module_ids:
                session.expire(old_module, ["lessons"])
                session.delete(old_module)

        # Transition status directly to target status (APPROVED after full course readiness, or DESIGNING_COURSE mid-pipeline)
        course.status = final_status
        if commit:
            session.commit()
        else:
            session.flush()

        return persisted_modules

    def update_lesson(
        self,
        session: Session,
        lesson_id: str,
        update_data: LessonUpdate,
    ) -> Lesson:
        """Applies instructor edits to an individual lesson."""
        lesson = session.query(Lesson).filter(Lesson.id == lesson_id).first()
        if not lesson:
            raise ValueError(f"Lesson with ID '{lesson_id}' not found.")

        if update_data.title is not None:
            lesson.title = update_data.title
        if update_data.estimated_minutes is not None:
            lesson.estimated_minutes = update_data.estimated_minutes
        if update_data.learning_objectives is not None:
            lesson.learning_objectives = update_data.learning_objectives
        if update_data.target_concept_ids is not None:
            lesson.target_concept_ids = [str(cid) for cid in update_data.target_concept_ids]
        if update_data.source_chunk_ids is not None:
            lesson.source_chunk_ids = [str(cid) for cid in update_data.source_chunk_ids]

        session.commit()
        session.refresh(lesson)
        return lesson

    def update_module(
        self,
        session: Session,
        module_id: str,
        update_data: ModuleUpdate,
    ) -> Module:
        """Applies instructor edits to a module."""
        module = session.query(Module).filter(Module.id == module_id).first()
        if not module:
            raise ValueError(f"Module with ID '{module_id}' not found.")

        if update_data.title is not None:
            module.title = update_data.title
        if update_data.description is not None:
            module.description = update_data.description

        session.commit()
        session.refresh(module)
        return module

    def reorder_lessons(
        self,
        session: Session,
        module_id: str,
        ordered_lesson_ids: List[str],
    ) -> List[Lesson]:
        """Re-sequences lessons within a module according to instructor ordering."""
        lessons = session.query(Lesson).filter(Lesson.module_id == module_id).all()
        lesson_map = {les.id: les for les in lessons}

        for new_seq, les_id in enumerate(ordered_lesson_ids, start=1):
            if les_id in lesson_map:
                lesson_map[les_id].sequence_order = new_seq

        session.commit()
        return sorted(lessons, key=lambda l: l.sequence_order)
