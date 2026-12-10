"""
Eduvance AI - Content Extraction Persistence Layer
WBS 3.2 - Step 5: Database Persistence Service

Persists ContentExtractionOutput into SQLAlchemy 2.0 tables:
- content_chunks (ContentChunk)
- concepts (Concept)
- Updates Document.upload_status -> "EXTRACTED"
- Updates Course.status -> "EXTRACTED"

Owner: Member 2 (Content and RAG Engineer)
"""

from typing import Dict, List, Optional
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from Database.models.all_models import Concept, ContentChunk, Course, Document, DocumentPage, DocumentRevision
from .schemas import ContentExtractionOutput, DifficultyLevel, ExtractedChunk, ExtractedConcept, ExtractedPage


class ExtractionPersistenceService:
    """Handles database persistence and loading for Content Agent extraction outputs."""

    def save_document_pages(self, session, course_id, document_id, pages, commit=False):
        document = session.get(Document, str(document_id))
        if not document or document.course_id != str(course_id):
            raise ValueError("Page source does not belong to this course")
        active = session.scalar(select(DocumentRevision).where(DocumentRevision.document_id == document.id,
                                                              DocumentRevision.state == "ACTIVE"))
        source_version = active.version_number if active else 1
        for page in pages:
            page.source_version = source_version
            row = session.scalar(select(DocumentPage).where(DocumentPage.document_id == document.id,
                DocumentPage.source_version == source_version, DocumentPage.page_number == page.page_number))
            if row is None:
                row = DocumentPage(document_id=document.id, source_version=source_version, page_number=page.page_number)
                session.add(row)
            if row.corrected_text is not None:
                page.text = row.corrected_text
                page.refined_text = None
                page.char_count, page.word_count = len(page.text), len(page.text.split())
                page.needs_review = False
                page.quality_flags = dict(row.quality_flags_json or {})
                continue
            for key, value in dict(extracted_text=page.text, refined_text=page.refined_text,
                char_count=page.char_count, word_count=page.word_count,
                extraction_method=page.extraction_method, page_classification=page.page_classification,
                engine_name=page.engine_name, engine_version=page.engine_version,
                confidence=page.confidence, needs_review=page.needs_review,
                bounding_boxes_json=page.bounding_boxes, quality_flags_json=page.quality_flags).items():
                setattr(row, key, value)
        session.flush()
        document.upload_status = "NEEDS_REVIEW" if session.scalar(select(DocumentPage.id).where(
            DocumentPage.document_id == document.id, DocumentPage.source_version == source_version,
            DocumentPage.needs_review == True).limit(1)) else "PAGES_EXTRACTED"
        session.flush()
        if commit:
            session.commit()

    def save_extraction_output(
        self,
        session: Session,
        extraction: ContentExtractionOutput,
        commit: bool = True,
        llm_gateway=None,
    ) -> None:
        """
        Persists extracted chunks and domain concepts into the database within a transaction.
        Updates document upload statuses and the parent course status.
        """
        course_id_str = str(extraction.course_id)
        for doc_id in {page.document_id for page in extraction.pages}:
            self.save_document_pages(session, extraction.course_id, doc_id,
                [page for page in extraction.pages if page.document_id == doc_id])

        # 1. Save Content Chunks
        chunk_id_map: Dict[str, ContentChunk] = {}
        for chunk in extraction.chunks:
            source_page = next((p for p in extraction.pages if p.document_id == chunk.document_id and p.page_number == chunk.page_number), None)
            metadata = {"section_header": chunk.section_header} if chunk.section_header else {}
            if source_page:
                metadata.update(source_version=source_page.source_version,
                    correction_version=source_page.quality_flags.get("correction_version", 0))
            chunk_orm = ContentChunk(
                id=str(chunk.chunk_id),
                document_id=str(chunk.document_id),
                chunk_index=chunk.chunk_index,
                page_number=chunk.page_number,
                text_content=chunk.text_content,
                token_count=chunk.token_count,
                metadata_json=metadata,
            )
            session.add(chunk_orm)
            chunk_id_map[str(chunk.chunk_id)] = chunk_orm

        session.flush()

        # 2. Build name-to-UUID map for concept prerequisite resolution
        concept_name_to_id: Dict[str, str] = {c.name.casefold(): str(c.concept_id) for c in extraction.concepts}

        # 3. Save Concepts
        for concept in extraction.concepts:
            # Map prerequisite names to resolved concept IDs
            resolved_prereq_ids = [
                concept_name_to_id[p_name.casefold()]
                for p_name in concept.prerequisite_names
                if p_name.casefold() in concept_name_to_id
            ]

            concept_orm = Concept(
                id=str(concept.concept_id),
                course_id=course_id_str,
                name=concept.name,
                description=concept.description,
                difficulty=concept.difficulty.value if hasattr(concept.difficulty, "value") else str(concept.difficulty),
                prerequisite_concept_ids=resolved_prereq_ids,
                source_chunk_ids=[str(cid) for cid in concept.source_chunk_ids],
            )
            session.add(concept_orm)

        # 3. Generate & store chunk vector embeddings in sqlite-vec / DB (best-effort fail-open)
        try:
            from AI_Modules.Tutor_RAG.vector_store import CourseVectorStore
            CourseVectorStore().index_course_chunks(
                session=session,
                course_id=course_id_str,
                chunks=list(chunk_id_map.values()),
                llm_gateway=llm_gateway,
                commit=False,
            )
        except Exception:
            pass

        # 4. Update Document upload_status for affected documents
        unique_doc_ids = {str(chunk.document_id) for chunk in extraction.chunks} | {str(page.document_id) for page in extraction.pages}
        for doc_id_str in unique_doc_ids:
            doc = session.scalar(select(Document).where(Document.id == doc_id_str))
            if doc:
                doc.upload_status = "EXTRACTED"

        # 5. Update Course status to EXTRACTED
        course = session.scalar(select(Course).where(Course.id == course_id_str))
        if course:
            course.status = "EXTRACTED"

        if commit:
            session.commit()
        else:
            session.flush()

    def load_extraction_output(
        self,
        session: Session,
        course_id: UUID,
    ) -> Optional[ContentExtractionOutput]:
        """Loads and reconstructs a ContentExtractionOutput schema from the database."""
        course_id_str = str(course_id)

        # Query all documents for this course
        docs = session.scalars(select(Document).where(Document.course_id == course_id_str)).all()
        if not docs:
            return None

        doc_ids = [d.id for d in docs]
        chunks_orm = session.scalars(
            select(ContentChunk)
            .where(ContentChunk.document_id.in_(doc_ids))
            .order_by(ContentChunk.chunk_index)
        ).all()

        concepts_orm = session.scalars(
            select(Concept).where(Concept.course_id == course_id_str)
        ).all()

        if not chunks_orm or not concepts_orm:
            return None

        # Map concepts by ID to resolve prerequisite names
        id_to_name: Dict[str, str] = {c.id: c.name for c in concepts_orm}

        chunks: List[ExtractedChunk] = [
            ExtractedChunk(
                chunk_id=UUID(c.id),
                document_id=UUID(c.document_id),
                chunk_index=c.chunk_index,
                page_number=c.page_number,
                text_content=c.text_content,
                token_count=c.token_count,
                section_header=c.metadata_json.get("section_header") if c.metadata_json else None,
            )
            for c in chunks_orm
        ]

        concepts: List[ExtractedConcept] = [
            ExtractedConcept(
                concept_id=UUID(c.id),
                name=c.name,
                description=c.description,
                difficulty=DifficultyLevel(c.difficulty) if c.difficulty in DifficultyLevel._value2member_map_ else DifficultyLevel.BEGINNER,
                prerequisite_names=[id_to_name[pid] for pid in (c.prerequisite_concept_ids or []) if pid in id_to_name],
                source_chunk_ids=[UUID(cid) for cid in (c.source_chunk_ids or [])],
            )
            for c in concepts_orm
        ]

        active_versions = {r.document_id: r.version_number for r in session.scalars(
            select(DocumentRevision).where(DocumentRevision.document_id.in_(doc_ids), DocumentRevision.state == "ACTIVE"))}
        pages = [ExtractedPage(document_id=UUID(row.document_id), page_number=row.page_number,
            source_version=row.source_version, text=row.corrected_text if row.corrected_text is not None else row.extracted_text,
            refined_text=row.refined_text if row.corrected_text is None else None,
            char_count=len(row.corrected_text) if row.corrected_text is not None else row.char_count,
            word_count=len(row.corrected_text.split()) if row.corrected_text is not None else row.word_count, extraction_method=row.extraction_method,
            page_classification=row.page_classification, engine_name=row.engine_name,
            engine_version=row.engine_version, confidence=row.confidence, needs_review=row.needs_review,
            bounding_boxes=row.bounding_boxes_json or [], quality_flags=row.quality_flags_json or {})
            for row in session.scalars(select(DocumentPage).where(DocumentPage.document_id.in_(doc_ids))
                                       .order_by(DocumentPage.document_id, DocumentPage.page_number))
            if row.source_version == active_versions.get(row.document_id, 1)]
        return ContentExtractionOutput(
            course_id=course_id,
            chunks=chunks,
            concepts=concepts,
            pages=pages,
        )
