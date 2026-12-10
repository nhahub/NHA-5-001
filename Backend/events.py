"""
Eduvance AI - Learner Events REST API Router
WBS 5.2 - Telemetry Ingestion & Audit Log

Provides authenticated REST endpoints for logging learner events and querying telemetry.

Owner: Member 1 (Project Manager and Backend/Deployment Engineer)
"""

from typing import List
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from Backend.auth import AuthDependencies
from Backend.core.config import Settings
from Backend.courses import owned_course
from Backend.core.progress_schemas import LearnerEventCreate, LearnerEventResponse
from Backend.services.event_service import EventService
from Backend.services.llm_gateway import LLMGateway
from Database.models.all_models import Course, Lesson, Module, User


def event_router(
    dependencies: AuthDependencies,
    app_settings: Settings | None = None,
    llm_gateway: LLMGateway | None = None,
) -> APIRouter:
    router = APIRouter(prefix="/events", tags=["Learner Events"])
    gateway = llm_gateway or LLMGateway(settings=app_settings)
    event_service = EventService(llm_gateway=gateway)

    @router.post("", response_model=LearnerEventResponse, status_code=201)
    def record_learner_event(
        event_data: LearnerEventCreate,
        current_user: User = Depends(dependencies.current_user),
        session: Session = Depends(dependencies.database),
    ):
        """
        Ingests a learner telemetry event (VIDEO_WATCHED, QUIZ_ATTEMPT, TUTOR_QUERY, EXERCISE_SUBMITTED)
        and synchronizes lesson completion and concept mastery states.
        """
        # Verify course exists and is owned by current user
        course = owned_course(session, event_data.course_id, current_user.id)

        try:
            event = event_service.ingest_event(
                session=session,
                user_id=UUID(current_user.id),
                event_data=event_data,
            )
            return event
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

    @router.get("/course/{course_id}", response_model=List[LearnerEventResponse])
    def list_course_events(
        course_id: UUID,
        limit: int = Query(default=50, ge=1, le=100),
        current_user: User = Depends(dependencies.current_user),
        session: Session = Depends(dependencies.database),
    ):
        """
        Queries learner interaction events for a given course container.
        """
        course = owned_course(session, course_id, current_user.id)

        events = event_service.get_course_events(
            session=session,
            course_id=course_id,
            user_id=UUID(current_user.id),
            limit=limit,
        )
        return events

    @router.get("/lesson/{lesson_id}", response_model=List[LearnerEventResponse])
    def list_lesson_events(
        lesson_id: UUID,
        limit: int = Query(default=50, ge=1, le=100),
        current_user: User = Depends(dependencies.current_user),
        session: Session = Depends(dependencies.database),
    ):
        """
        Queries learner interaction events for a specific lesson container.
        """
        lesson = (
            session.query(Lesson)
            .join(Module, Lesson.module_id == Module.id)
            .join(Course, Module.course_id == Course.id)
            .filter(Lesson.id == str(lesson_id), Course.user_id == str(current_user.id))
            .first()
        )
        if not lesson:
            raise HTTPException(status_code=404, detail="Lesson not found.")

        events = event_service.get_lesson_events(
            session=session,
            lesson_id=lesson_id,
            user_id=UUID(current_user.id),
            limit=limit,
        )
        return events

    return router
