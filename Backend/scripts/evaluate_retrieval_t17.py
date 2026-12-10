"""Offline paired retrieval evaluation; no production DB or model downloads."""
import json
import time
import tracemalloc
from pathlib import Path

from AI_Modules.Tutor_RAG.retriever import CourseRetriever
from Backend.tests.fixtures.v2_legacy_retriever import CourseRetriever as LegacyRetriever
from Backend.scripts.run_v2_baseline_eval import _create_isolated_session, _evaluate_curriculum_and_rag


class MeasuredRetriever:
    def __init__(self, retriever):
        self.retriever = retriever
        self.latencies = []
        self.peaks = []

    def retrieve_chunks(self, *args, **kwargs):
        tracemalloc.start()
        started = time.perf_counter()
        try:
            return self.retriever.retrieve_chunks(*args, **kwargs)
        finally:
            self.latencies.append((time.perf_counter() - started) * 1000)
            self.peaks.append(tracemalloc.get_traced_memory()[1])
            tracemalloc.stop()


def evaluate():
    report = {}
    for name, implementation in (("legacy_bm25", LegacyRetriever), ("normalized_bm25", CourseRetriever)):
        measured = MeasuredRetriever(implementation())
        with _create_isolated_session() as session:
            metrics = _evaluate_curriculum_and_rag(session, measured)["rag"]
        report[name] = {
            "rag": metrics,
            "retrieval_calls": len(measured.latencies),
            "mean_retrieval_ms": sum(measured.latencies) / len(measured.latencies),
            "max_python_allocation_bytes": max(measured.peaks),
        }
    return report


if __name__ == "__main__":
    destination = Path(__file__).resolve().parents[2] / "Documentation" / "T17_RETRIEVAL_RESULTS.json"
    destination.write_text(json.dumps(evaluate(), indent=2) + "\n", encoding="utf-8")
    print(destination)
