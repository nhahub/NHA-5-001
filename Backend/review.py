"""Owner-only source-linked outline review, editing and prerequisite validation."""
from uuid import UUID
import hashlib
import json
from fastapi import APIRouter, Depends, Response
from sqlalchemy.orm import Session
from sqlalchemy import select, func
from AI_Modules.CourseDesign.schemas import CourseDesignOutput
from Backend.auth import AuthDependencies
from Backend.courses import owned_course
from Database.models.all_models import Course, Concept, ContentChunk, Document, DocumentPage, DocumentRevision, Module, Lesson, User


def outline_digest(session, course):
    return hashlib.sha256(json.dumps(outline(session, course), sort_keys=True).encode()).hexdigest()


def check_outline_version(session, course, expected):
    if expected and expected.strip('"') != outline_digest(session, course):
        raise HTTPException(412, "Outline changed; reload it before saving or approving")


def outline(session, course):
    return {"course_title": course.title, "description": course.description,
            "modules": [{"id": m.id, "module_sequence": m.sequence_order, "title": m.title,
                         "description": m.description,
                         "lessons": [{"id": l.id, "lesson_sequence": l.sequence_order, "title": l.title,
                                      "estimated_minutes": l.estimated_minutes,
                                      "learning_objectives": l.learning_objectives,
                                      "target_concept_ids": l.target_concept_ids,
                                      "source_chunk_ids": l.source_chunk_ids}
                                     for l in sorted(m.lessons, key=lambda x: x.sequence_order)]}
                        for m in session.query(Module).filter_by(course_id=course.id).order_by(Module.sequence_order)]}


def validate_outline(session, course_id, design):
    concepts = {c.id: c for c in session.query(Concept).filter_by(course_id=course_id)}
    chunks = {c.id for c in session.query(ContentChunk).join(Document).filter(Document.course_id == course_id)}
    positions = {}
    if [m.module_sequence for m in design.modules] != list(range(1, len(design.modules)+1)):
        raise ValueError("Module sequence must be consecutive and ordered")
    for mi, module in enumerate(design.modules):
        if [l.lesson_sequence for l in module.lessons] != list(range(1, len(module.lessons)+1)):
            raise ValueError("Lesson sequence must be consecutive and ordered")
        for li, lesson in enumerate(module.lessons):
            if not lesson.title.strip() or any(not v.strip() for v in lesson.learning_objectives):
                raise ValueError("Titles and objectives must not be blank")
            if not set(map(str, lesson.source_chunk_ids)) <= chunks:
                raise ValueError("Source reference outside course")
            for ci, cid in enumerate(map(str, lesson.target_concept_ids)):
                if cid not in concepts:
                    raise ValueError("Concept reference outside course")
                positions.setdefault(cid, (mi, li, ci))
    for cid, position in positions.items():
        for prerequisite in concepts[cid].prerequisite_concept_ids or []:
            if prerequisite not in positions or positions[prerequisite] > position:
                raise ValueError("Prerequisites must be taught before dependent topics")
    # A cycle cannot be made valid by grouping its nodes in one lesson.
    from AI_Modules.Extraction.persistence import ExtractionPersistenceService
    from AI_Modules.CourseDesign.course_designer import CourseDesigner
    extracted = ExtractionPersistenceService().load_extraction_output(session, UUID(course_id))
    if extracted is None:
        raise ValueError("Saved extraction is required")
    CourseDesigner()._order_concepts_pedagogically(extracted.concepts)
    from AI_Modules.CourseDesign.hierarchical_workflow import OutlineReviewerAgent
    coverage = OutlineReviewerAgent().compute_coverage(design, extracted)
    if coverage.missing_concept_ids:
        raise ValueError("Outline must retain all extracted concepts")
    expected_sources = {str(cid) for concept in extracted.concepts for cid in concept.source_chunk_ids}
    if expected_sources.intersection(map(str, coverage.uncovered_chunk_ids)):
        raise ValueError("Outline must retain the source evidence for its concepts")
    if any(count == 0 for count in coverage.document_coverage.values()):
        raise ValueError("Outline must retain coverage of every source document")
    return coverage


def validate_saved_outline(session, course):
    unresolved = session.scalar(select(DocumentPage.id).join(Document, DocumentPage.document_id == Document.id)
        .outerjoin(DocumentRevision, (DocumentRevision.document_id == Document.id) & (DocumentRevision.state == "ACTIVE"))
        .where(Document.course_id == course.id, DocumentPage.needs_review == True,
               DocumentPage.source_version == func.coalesce(DocumentRevision.version_number, 1)).limit(1))
    if unresolved:
        raise ValueError("Source pages require extraction review before finalizing the course")
    return validate_outline(session, course.id, CourseDesignOutput.model_validate(outline(session, course)))


def review_router(dependencies: AuthDependencies):
    router = APIRouter(prefix="/courses", tags=["Course review"])

    @router.get("/{course_id}/outline")
    def get_outline(course_id: UUID, response: Response, user: User = Depends(dependencies.current_user), session: Session = Depends(dependencies.database)):
        course = owned_course(session, course_id, user.id)
        response.headers['ETag'] = '"' + outline_digest(session, course) + '"'
        return outline(session, course)

    @router.get("/{course_id}/sources")
    def sources(course_id: UUID, user: User = Depends(dependencies.current_user), session: Session = Depends(dependencies.database)):
        owned_course(session, course_id, user.id)
        return [{"id": c.id, "document_id": c.document_id, "filename": c.document.filename,
                 "page_number": c.page_number, "text": c.text_content}
                for c in session.query(ContentChunk).join(Document).filter(Document.course_id == str(course_id)).order_by(ContentChunk.chunk_index)]

    @router.get("/{course_id}/concepts")
    def concepts(course_id: UUID, user: User = Depends(dependencies.current_user), session: Session = Depends(dependencies.database)):
        owned_course(session, course_id, user.id)
        return [{"id": c.id, "name": c.name, "prerequisite_concept_ids": c.prerequisite_concept_ids,
                 "source_chunk_ids": c.source_chunk_ids} for c in session.query(Concept).filter_by(course_id=str(course_id))]

    return router
