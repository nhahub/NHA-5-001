"""
Eduvance AI - Course-Specific Tutor REST API
WBS 4.2 - Step 4: Tutor Endpoints & Course Isolation

Provides authenticated REST endpoints for querying the course-specific RAG tutor:
- POST /courses/{course_id}/tutor/query
- Guarantees strict multi-tenant course ownership and access isolation (404 on foreign/missing).
- Ingests learner telemetry event (TUTOR_QUERY) for auditing.
- Returns Contract 4 compliant TutorResponseOutput.

Owner: Member 2 (Content and RAG Engineer)
"""

from uuid import UUID

from fastapi import APIRouter, Depends, Response
from sqlalchemy.orm import Session

from AI_Modules.Tutor_RAG.schemas import TutorQueryRequest, TutorResponseOutput
from AI_Modules.Tutor_RAG.tutor_engine import TutorEngine
from Backend.auth import AuthDependencies
from Backend.core.config import Settings
from Backend.core.progress_schemas import LearnerEventCreate
from Backend.courses import owned_course, owned_lesson
from Backend.services.event_service import EventService
from Backend.services.llm_gateway import LLMGateway
from Backend.services.tutor_graph import TutorGraph
from Database.models.all_models import User


def tutor_router(
    dependencies: AuthDependencies,
    tutor_engine: TutorEngine | None = None,
    app_settings: Settings | None = None,
    llm_gateway: LLMGateway | None = None,
) -> APIRouter:
    router = APIRouter(prefix="/courses", tags=["AI Tutor"])
    if tutor_engine is not None:
        engine = tutor_engine
    else:
        gateway = llm_gateway or LLMGateway(settings=app_settings)
        engine = TutorEngine(llm_gateway=gateway)
    event_service = EventService()

    @router.post(
        "/{course_id}/tutor/query",
        response_model=TutorResponseOutput,
        summary="Query course-specific RAG tutor",
        description=(
            "Queries the AI tutor using source documents strictly associated with the course. "
            "Returns grounded answers with citations or an explicit abstention if out of scope."
        ),
    )
    def query_tutor(
        course_id: UUID,
        payload: TutorQueryRequest,
        response: Response,
        user: User = Depends(dependencies.current_user),
        session: Session = Depends(dependencies.database),
    ) -> TutorResponseOutput:
        # 1. Enforce strict course & optional lesson ownership isolation
        # Returns 404 for non-existent courses/lessons OR foreign users
        owned_course(session, course_id, user.id)
        if payload.lesson_id is not None:
            owned_lesson(session, course_id, payload.lesson_id, user.id)

        # 2. Execute grounded query and abstention evaluation
        graph = TutorGraph(session, course_id, user.id, engine)
        tutor_response = graph.run(payload)
        response.headers["X-AI-Run-ID"] = graph.run_id

        # 3. Best-effort learner telemetry audit logging
        try:
            event_service.ingest_event(
                session=session,
                user_id=UUID(user.id),
                event_data=LearnerEventCreate(
                    course_id=course_id,
                    lesson_id=payload.lesson_id,
                    event_type="TUTOR_QUERY",
                    payload={
                        "query": payload.query,
                        "is_abstention": tutor_response.is_abstention,
                        "confidence_score": tutor_response.confidence_score,
                        "citations_count": len(tutor_response.citations),
                    },
                ),
            )
        except Exception:
            # Audit log failure must not block the tutor response to learner
            session.rollback()

        response.headers["Cache-Control"] = "no-store"
        return tutor_response

    return router

