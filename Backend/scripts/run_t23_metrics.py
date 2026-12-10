"""Frozen T02 comparison with the actual bounded Tutor graph, offline and isolated."""
import json
from pathlib import Path
from unittest.mock import patch

from AI_Modules.Tutor_RAG.retriever import CourseRetriever
from AI_Modules.Tutor_RAG.tutor_engine import TutorEngine
from Backend.services.tutor_graph import TutorGraph
from Backend.scripts import run_v2_baseline_eval as baseline
from Backend.tests.fixtures.v2_legacy_retriever import CourseRetriever as LegacyRetriever
from Database.models.all_models import Course, ContentChunk, Document


def evaluate():
    anchors = []
    class GraphAdapter:
        def __init__(self, retriever):
            self.engine = TutorEngine(retriever=retriever)
        def answer_query(self, session, course_id, request):
            course = session.get(Course, str(course_id))
            response = TutorGraph(session, course_id, course.user_id, self.engine).run(request)
            for citation in response.citations:
                chunk = session.get(ContentChunk, str(citation.chunk_id))
                doc = session.get(Document, chunk.document_id) if chunk else None
                anchors.append(bool(doc and doc.course_id == str(course_id) and
                    doc.filename == citation.document_name and chunk.page_number == citation.page_number and
                    1 <= citation.page_number <= doc.page_count))
            return response
    with baseline._create_isolated_session() as session:
        legacy = baseline._evaluate_curriculum_and_rag(session, LegacyRetriever())
    with baseline._create_isolated_session() as session, patch.object(baseline, "TutorEngine", GraphAdapter):
        current = baseline._evaluate_curriculum_and_rag(session, CourseRetriever())
    return {"date": "2026-12-04", "scope": "unchanged synthetic T02 corpus; current graph uses deterministic synthesis; no live model",
            "legacy": legacy, "current_graph": current,
            "returned_citations": len(anchors), "valid_returned_citation_anchors": sum(anchors),
            "returned_citation_anchor_validity": sum(anchors) / len(anchors) if anchors else None,
            "thresholds": {"grounded_answers": 0.9, "out_of_scope_abstention": 0.9, "citation_anchor_validity": 0.95},
            "note": "T02 tutor_citation_page_validity is expected-page coverage over all queries, not precision over returned citations. Human semantic correctness is unverified."}


if __name__ == "__main__":
    report = evaluate()
    path = Path(__file__).resolve().parents[2] / "Documentation" / "T23_METRICS.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
