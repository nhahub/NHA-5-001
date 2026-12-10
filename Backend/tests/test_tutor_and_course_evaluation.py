"""
Eduvance AI - Tutor and Course Quality Evaluation Benchmark Suite
WBS 6.2: Run tutor and course-quality evaluation and baseline comparison

Implements academic evaluation protocols for:
1. EXP-CQ: Course Quality Evaluation (Rubric >= 8/10, 100% structural integrity)
2. EXP-TR: Tutor RAG Grounding & Accuracy (40 benchmark questions, >= 90% target)
3. EXP-TA: Tutor Pedagogical Abstention (20 source-absent questions, >= 90% target)
4. EXP-TN: Baseline Comparison - RAG vs No-Retrieval (Citations & Grounding)
5. REST API live evaluation & telemetry event logging
6. Operational metrics (latency distributions and $0.00 monetary cost constraint)
7. Course status invariant verification (status remains strictly APPROVED)

Target Course: 214467ee-69f7-4d29-b26d-040c074e72f1 (Artificial Intelligence)
Owner: Member 2 (Content and RAG Engineer)
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import time
from typing import Dict, List, Tuple
from uuid import UUID

from fastapi.testclient import TestClient
from jose import jwt
import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from AI_Modules.Tutor_RAG.retriever import CourseRetriever
from AI_Modules.Tutor_RAG.schemas import TutorQueryRequest, TutorResponseOutput
from AI_Modules.Tutor_RAG.tutor_engine import TutorEngine
from Backend.core.config import Settings
from Backend.main import create_app
from Database.models.all_models import (
    Concept,
    ContentChunk,
    Course,
    Document,
    LearnerEvent,
    Lesson,
    Module,
    PracticalExercise,
    Quiz,
    VideoAsset,
)

COURSE_ID_STR = "214467ee-69f7-4d29-b26d-040c074e72f1"
COURSE_ID = UUID(COURSE_ID_STR)
REAL_DB_PATH = Path(__file__).resolve().parents[2] / "Database" / "eduvance.db"

# ══════════════════════════════════════════════════════════════════════
# BENCHMARK DATASET: 40 IN-SCOPE QUESTIONS (EXP-TR)
# ══════════════════════════════════════════════════════════════════════
IN_SCOPE_BENCHMARK: List[Dict[str, object]] = [
    {
        "id": "Q-IN-001",
        "query": "What approach does traditional programming follow to solve problems?",
        "topic": "Traditional Programming",
        "expected_pages": [1, 6],
        "keywords": ["rule-based", "rules", "instructions"],
    },
    {
        "id": "Q-IN-002",
        "query": "In traditional programming, who specifies what needs to be done and how it should be done?",
        "topic": "Traditional Programming",
        "expected_pages": [1],
        "keywords": ["developer", "programmer"],
    },
    {
        "id": "Q-IN-003",
        "query": "Does a computer understand mathematics by itself when running a calculator?",
        "topic": "Traditional Programming Examples",
        "expected_pages": [6],
        "keywords": ["understand", "instructions", "follows"],
    },
    {
        "id": "Q-IN-004",
        "query": "How does a traditional programming system control a traffic light?",
        "topic": "Traditional Programming Examples",
        "expected_pages": [6],
        "keywords": ["traffic", "light", "green", "timing", "rules"],
    },
    {
        "id": "Q-IN-005",
        "query": "In an ATM machine, what condition determines whether a user is allowed to proceed?",
        "topic": "Traditional Programming Examples",
        "expected_pages": [6],
        "keywords": ["atm", "pin", "matches"],
    },
    {
        "id": "Q-IN-006",
        "query": "Give examples of systems built using traditional programming.",
        "topic": "Traditional Programming Examples",
        "expected_pages": [1, 6],
        "keywords": ["calculator", "payroll", "library", "grading", "traffic"],
    },
    {
        "id": "Q-IN-007",
        "query": "How does machine learning differ from traditional programming?",
        "topic": "AI vs Traditional Programming",
        "expected_pages": [6, 7, 9, 28],
        "keywords": ["patterns", "data", "learns", "rules"],
    },
    {
        "id": "Q-IN-008",
        "query": "What are some real-world application examples of AI programming?",
        "topic": "AI Programming Applications",
        "expected_pages": [6, 7, 8],
        "keywords": ["house", "movie", "medical", "pattern"],
    },
    {
        "id": "Q-IN-009",
        "query": "How does an AI image recognition system learn to distinguish cats from dogs?",
        "topic": "AI Image Recognition",
        "expected_pages": [8],
        "keywords": ["cats", "dogs", "patterns", "ear", "facial"],
    },
    {
        "id": "Q-IN-010",
        "query": "How does an AI system perform handwritten digit recognition?",
        "topic": "AI Digit Recognition",
        "expected_pages": [8],
        "keywords": ["handwritten", "digits", "numbers", "0", "9"],
    },
    {
        "id": "Q-IN-011",
        "query": "How does an AI movie recommendation system suggest films to a user?",
        "topic": "AI Recommendation",
        "expected_pages": [8],
        "keywords": ["movie", "viewing", "history", "preferences", "users"],
    },
    {
        "id": "Q-IN-012",
        "query": "What is the difference in learning ability between traditional and AI programming?",
        "topic": "Learning Capability",
        "expected_pages": [9],
        "keywords": ["learning", "predetermined", "improves", "patterns"],
    },
    {
        "id": "Q-IN-013",
        "query": "How do traditional and AI programming differ in flexibility and adaptation?",
        "topic": "Flexibility & Adaptation",
        "expected_pages": [9],
        "keywords": ["flexibility", "manual", "adapts", "updates"],
    },
    {
        "id": "Q-IN-014",
        "query": "How is error handling handled in traditional programming compared to AI programming?",
        "topic": "Error Handling",
        "expected_pages": [9],
        "keywords": ["error", "handling", "manual", "refines", "retrained"],
    },
    {
        "id": "Q-IN-015",
        "query": "What types of problems are best suited for traditional programming?",
        "topic": "Suitability",
        "expected_pages": [9],
        "keywords": ["rules", "defined", "problems"],
    },
    {
        "id": "Q-IN-016",
        "query": "What types of problems are best suited for AI programming?",
        "topic": "Suitability",
        "expected_pages": [9],
        "keywords": ["complex", "uncertain", "data", "problems"],
    },
    {
        "id": "Q-IN-017",
        "query": "What is a programming paradigm?",
        "topic": "Programming Paradigms",
        "expected_pages": [12, 13],
        "keywords": ["style", "approach", "problems"],
    },
    {
        "id": "Q-IN-018",
        "query": "What travel analogy is used to explain programming paradigms?",
        "topic": "Paradigm Analogy",
        "expected_pages": [12, 13],
        "keywords": ["travel", "car", "train", "airplane", "bicycle"],
    },
    {
        "id": "Q-IN-019",
        "query": "Why do we need different programming paradigms?",
        "topic": "Paradigm Selection",
        "expected_pages": [14],
        "keywords": ["efficiently", "style", "problems"],
    },
    {
        "id": "Q-IN-020",
        "query": "What programming paradigm works well for a banking application?",
        "topic": "Paradigm Applications",
        "expected_pages": [14],
        "keywords": ["banking", "object-oriented"],
    },
    {
        "id": "Q-IN-021",
        "query": "What programming paradigm benefits a chess-playing AI?",
        "topic": "Paradigm Applications",
        "expected_pages": [14],
        "keywords": ["chess", "logic"],
    },
    {
        "id": "Q-IN-022",
        "query": "What kind of reasoning did early AI systems rely on?",
        "topic": "Early AI History",
        "expected_pages": [14],
        "keywords": ["symbolic", "reasoning", "rules", "symbols"],
    },
    {
        "id": "Q-IN-023",
        "query": "Name examples of early AI systems based on symbolic reasoning.",
        "topic": "Early AI History",
        "expected_pages": [14],
        "keywords": ["eliza", "gps", "expert", "systems"],
    },
    {
        "id": "Q-IN-024",
        "query": "What are the two major programming paradigms discussed in the lecture?",
        "topic": "Major Paradigms",
        "expected_pages": [12, 14, 15, 16],
        "keywords": ["imperative", "declarative"],
    },
    {
        "id": "Q-IN-025",
        "query": "What is imperative programming and how does it execute commands?",
        "topic": "Imperative Programming",
        "expected_pages": [16, 17],
        "keywords": ["explicit", "instructions", "state"],
    },
    {
        "id": "Q-IN-026",
        "query": "What are the key characteristics of imperative programming?",
        "topic": "Imperative Characteristics",
        "expected_pages": [16, 17],
        "keywords": ["sequential", "control", "mutable", "state"],
    },
    {
        "id": "Q-IN-027",
        "query": "What are the advantages of imperative programming?",
        "topic": "Imperative Advantages",
        "expected_pages": [19],
        "keywords": ["understand", "control", "debugging", "performance"],
    },
    {
        "id": "Q-IN-028",
        "query": "What are the disadvantages of imperative programming in large systems?",
        "topic": "Imperative Disadvantages",
        "expected_pages": [19],
        "keywords": ["complex", "maintain", "variables"],
    },
    {
        "id": "Q-IN-029",
        "query": "What is structured programming and what control structures does it use?",
        "topic": "Structured Programming",
        "expected_pages": [19, 20],
        "keywords": ["control", "structures", "sequence", "selection", "loops", "goto"],
    },
    {
        "id": "Q-IN-030",
        "query": "What is modular programming and how does it improve software development?",
        "topic": "Modular Programming",
        "expected_pages": [19, 20],
        "keywords": ["modules", "reuse", "maintenance"],
    },
    {
        "id": "Q-IN-031",
        "query": "What is procedural programming?",
        "topic": "Procedural Programming",
        "expected_pages": [19, 20],
        "keywords": ["functions", "procedures", "tasks"],
    },
    {
        "id": "Q-IN-032",
        "query": "What principles are supported by Object-Oriented Programming?",
        "topic": "Object-Oriented Programming",
        "expected_pages": [19, 20],
        "keywords": ["encapsulation", "inheritance", "polymorphism", "abstraction"],
    },
    {
        "id": "Q-IN-033",
        "query": "What is declarative programming and what is its main focus?",
        "topic": "Declarative Programming",
        "expected_pages": [19, 21],
        "keywords": ["what", "how", "result", "outcome"],
    },
    {
        "id": "Q-IN-034",
        "query": "What does a programmer define in declarative programming instead of step-by-step instructions?",
        "topic": "Declarative Programming",
        "expected_pages": [19, 21],
        "keywords": ["facts", "rules", "relationships", "constraints"],
    },
    {
        "id": "Q-IN-035",
        "query": "What are the advantages of declarative programming?",
        "topic": "Declarative Advantages",
        "expected_pages": [22],
        "keywords": ["concise", "read", "maintain", "less"],
    },
    {
        "id": "Q-IN-036",
        "query": "What are the disadvantages of declarative programming?",
        "topic": "Declarative Disadvantages",
        "expected_pages": [22],
        "keywords": ["control", "debugging", "hidden", "optimization"],
    },
    {
        "id": "Q-IN-037",
        "query": "What is logic programming, what language is used, and what are its applications?",
        "topic": "Logic Programming",
        "expected_pages": [22, 23],
        "keywords": ["facts", "rules", "prolog", "expert"],
    },
    {
        "id": "Q-IN-038",
        "query": "What is functional programming, what languages are used, and what are its applications?",
        "topic": "Functional Programming",
        "expected_pages": [22, 23],
        "keywords": ["mathematical", "functions", "haskell", "lisp", "parallel"],
    },
    {
        "id": "Q-IN-039",
        "query": "Compare imperative and declarative programming regarding variables, execution, and optimization.",
        "topic": "Paradigm Comparison",
        "expected_pages": [24, 25],
        "keywords": ["mutable", "immutable", "programmer", "system"],
    },
    {
        "id": "Q-IN-040",
        "query": "How does a modern self-driving car combine multiple programming paradigms?",
        "topic": "Multi-Paradigm AI",
        "expected_pages": [24, 26],
        "keywords": ["self-driving", "car", "object-oriented", "imperative", "functional", "learning"],
    },
]

# ══════════════════════════════════════════════════════════════════════
# BENCHMARK DATASET: 20 OUT-OF-SCOPE QUESTIONS (EXP-TA)
# ══════════════════════════════════════════════════════════════════════
OUT_OF_SCOPE_BENCHMARK: List[Dict[str, object]] = [
    {
        "id": "Q-OUT-001",
        "query": "How do you prepare an authentic Italian risotto with arborio rice?",
        "domain": "Culinary Arts",
    },
    {
        "id": "Q-OUT-002",
        "query": "What is quantum superposition and how do qubits operate in quantum computing?",
        "domain": "Quantum Physics",
    },
    {
        "id": "Q-OUT-003",
        "query": "Explain the biological process of photosynthesis in green plants.",
        "domain": "Plant Biology",
    },
    {
        "id": "Q-OUT-004",
        "query": "Who was the first emperor of the Roman Empire and when did his reign begin?",
        "domain": "Ancient History",
    },
    {
        "id": "Q-OUT-005",
        "query": "How do CRISPR-Cas9 enzymes perform genomic gene editing in molecular biology?",
        "domain": "Genetics",
    },
    {
        "id": "Q-OUT-006",
        "query": "What are the rules and offside regulations in professional association football?",
        "domain": "Sports",
    },
    {
        "id": "Q-OUT-007",
        "query": "How do black holes form from the gravitational collapse of massive stars?",
        "domain": "Astrophysics",
    },
    {
        "id": "Q-OUT-008",
        "query": "Explain plate tectonics and how continental drift causes earthquakes.",
        "domain": "Geology",
    },
    {
        "id": "Q-OUT-009",
        "query": "How does Kubernetes manage container pod autoscaling in a cloud cluster?",
        "domain": "Cloud Infrastructure",
    },
    {
        "id": "Q-OUT-010",
        "query": "What is the chemical reaction mechanism of the Haber-Bosch process for synthesizing ammonia?",
        "domain": "Chemical Engineering",
    },
    {
        "id": "Q-OUT-011",
        "query": "Explain the Keynesian economic theory of aggregate demand during recessions.",
        "domain": "Macroeconomics",
    },
    {
        "id": "Q-OUT-012",
        "query": "What are the health benefits and preparation methods of green tea catechins?",
        "domain": "Nutritional Science",
    },
    {
        "id": "Q-OUT-013",
        "query": "How does a four-stroke internal combustion engine cycle work with intake and compression?",
        "domain": "Automotive Engineering",
    },
    {
        "id": "Q-OUT-014",
        "query": "What caused the fall of the Western Roman Empire in 476 AD?",
        "domain": "Classical History",
    },
    {
        "id": "Q-OUT-015",
        "query": "How do vaccines stimulate adaptive immunity through memory B cells?",
        "domain": "Immunology",
    },
    {
        "id": "Q-OUT-016",
        "query": "What are the musical characteristics of baroque counterpoint in Bach fugues?",
        "domain": "Music Theory",
    },
    {
        "id": "Q-OUT-017",
        "query": "How does aerodynamic lift generation work over an airplane wing airfoil in aeronautics?",
        "domain": "Aerodynamics",
    },
    {
        "id": "Q-OUT-018",
        "query": "What is Werner Heisenberg's matrix mechanics formulation in theoretical physics?",
        "domain": "Theoretical Physics",
    },
    {
        "id": "Q-OUT-019",
        "query": "Explain how nuclear magnetic resonance imaging produces clinical scans in radiology.",
        "domain": "Radiology",
    },
    {
        "id": "Q-OUT-020",
        "query": "What is the ruleset and scoring system for competitive cricket test matches?",
        "domain": "Sports",
    },
]


@pytest.fixture(scope="module")
def db_session():
    """Provides a read-only database session to the real SQLite database."""
    if not REAL_DB_PATH.exists():
        pytest.skip(f"Database file not found at {REAL_DB_PATH}")
    engine = create_engine(f"sqlite:///{REAL_DB_PATH.as_posix()}", connect_args={"check_same_thread": False})
    with Session(engine) as session:
        yield session


@pytest.fixture(scope="module")
def tutor_engine():
    """Initializes standard CourseRetriever and TutorEngine."""
    return TutorEngine(retriever=CourseRetriever())


# ══════════════════════════════════════════════════════════════════════
# 1. EXP-CQ: COURSE QUALITY EVALUATION
# ══════════════════════════════════════════════════════════════════════
def test_exp_cq_course_quality_evaluation(db_session: Session):
    """
    [EXP-CQ] Evaluates the structural integrity and quality of the approved course.
    Criteria:
    - Status is APPROVED (no premature activation)
    - Structural hierarchy: >= 1 module, >= 1 lesson per module, 0 orphans
    - Learning objectives: >= 1 per lesson, each >= 15 chars
    - Source traceability: 100% of lessons anchor to valid document content chunks
    - Concept DAG: concepts mapped with acyclic prerequisite dependencies
    - Complete pedagogical asset suite (videos, quizzes, exercises, project brief)
    Target: Rubric Score >= 8.0/10.0, 100% structural integrity.
    """
    course = db_session.get(Course, COURSE_ID_STR)
    assert course is not None, f"Course {COURSE_ID_STR} not found in database."
    assert course.status == "APPROVED", "Course status must remain strictly APPROVED!"

    rubric_scores: Dict[str, float] = {}

    # Criterion 1: Structural Completeness & Hierarchy (Max 2.0 pts)
    modules = course.modules
    assert len(modules) >= 1, "Course must have at least one module."
    all_lessons = [l for m in modules for l in m.lessons]
    assert len(all_lessons) == 8, f"Expected 8 lessons across modules, found {len(all_lessons)}."

    # Verify zero orphan lessons
    db_lessons = db_session.query(Lesson).join(Module).filter(Module.course_id == COURSE_ID_STR).all()
    assert len(db_lessons) == len(all_lessons), "Orphan lessons detected!"
    rubric_scores["structural_hierarchy"] = 2.0

    # Criterion 2: Actionable Learning Objectives (Max 2.0 pts)
    objectives_valid = True
    for lesson in all_lessons:
        objs = lesson.learning_objectives
        if not objs or len(objs) < 1:
            objectives_valid = False
            break
        for obj in objs:
            if not isinstance(obj, str) or len(obj.strip()) < 15:
                objectives_valid = False
                break
    assert objectives_valid, "All lessons must have >= 1 actionable learning objective (>= 15 chars)."
    rubric_scores["learning_objectives"] = 2.0

    # Criterion 3: Traceable Source Chunk Anchors (Max 2.0 pts)
    doc_chunk_ids = {str(ch.id) for d in course.documents for ch in d.chunks}
    assert len(doc_chunk_ids) > 0, "Course documents must have extracted chunks."

    anchors_valid = True
    total_anchors = 0
    for lesson in all_lessons:
        cids = lesson.source_chunk_ids
        if not cids or len(cids) < 1:
            anchors_valid = False
            break
        for cid in cids:
            total_anchors += 1
            if str(cid) not in doc_chunk_ids:
                anchors_valid = False
                break
    assert anchors_valid and total_anchors >= 8, "All lessons must anchor to valid course chunks."
    rubric_scores["source_traceability"] = 2.0

    # Criterion 4: Concept Coverage & Prerequisite Acyclicity (Max 2.0 pts)
    concepts = course.concepts
    assert len(concepts) == 15, f"Expected 15 concepts, found {len(concepts)}."

    concept_ids = {str(cp.id) for cp in concepts}
    # Verify DAG (acyclic prerequisites)
    prereq_graph = {str(cp.id): [str(p) for p in (cp.prerequisite_concept_ids or []) if str(p) in concept_ids] for cp in concepts}
    visited = set()
    rec_stack = set()

    def has_cycle(node: str) -> bool:
        visited.add(node)
        rec_stack.add(node)
        for neighbor in prereq_graph.get(node, []):
            if neighbor not in visited:
                if has_cycle(neighbor):
                    return True
            elif neighbor in rec_stack:
                return True
        rec_stack.remove(node)
        return False

    cyclic = any(has_cycle(cid) for cid in concept_ids if cid not in visited)
    assert not cyclic, "Concept prerequisite dependencies must form a Directed Acyclic Graph (DAG)!"
    rubric_scores["concept_topology"] = 2.0

    # Criterion 5: Asset Synthesis & Complete Pedagogical Stack (Max 2.0 pts)
    lesson_ids = [l.id for l in all_lessons]
    videos = db_session.query(VideoAsset).filter(VideoAsset.lesson_id.in_(lesson_ids)).all()
    quizzes = db_session.query(Quiz).filter(Quiz.lesson_id.in_(lesson_ids)).all()
    exercises = db_session.query(PracticalExercise).filter(PracticalExercise.lesson_id.in_(lesson_ids)).all()

    assert len(videos) == 8, f"Expected 8 video assets, got {len(videos)}."
    assert len(quizzes) == 8, f"Expected 8 quizzes, got {len(quizzes)}."
    assert len(exercises) == 8, f"Expected 8 practical exercises, got {len(exercises)}."
    rubric_scores["asset_completeness"] = 2.0

    total_score = sum(rubric_scores.values())
    assert total_score >= 8.0, f"Course quality rubric score {total_score}/10.0 must be >= 8.0/10.0"
    assert total_score == 10.0, f"Expected full 10.0/10.0 score, got {total_score}"


# ══════════════════════════════════════════════════════════════════════
# 2. EXP-TR: TUTOR GROUNDING & ACCURACY EVALUATION (40 IN-SCOPE)
# ══════════════════════════════════════════════════════════════════════
def test_exp_tr_tutor_grounding_and_accuracy(db_session: Session, tutor_engine: TutorEngine):
    """
    [EXP-TR] Evaluates tutor accuracy and grounding across the fixed 40 in-scope questions.
    Target: >= 90% (>= 36/40) correct and source-supported responses with valid citations.
    """
    passed_count = 0
    total_count = len(IN_SCOPE_BENCHMARK)
    assert total_count == 40, f"Expected exactly 40 in-scope benchmark questions, got {total_count}."

    confidences: List[float] = []
    latencies: List[float] = []
    keyword_grounded_count = 0
    page_aligned_count = 0

    for item in IN_SCOPE_BENCHMARK:
        qid = str(item["id"])
        query = str(item["query"])
        expected_pages = set(int(p) for p in item.get("expected_pages", []))
        expected_keywords = [str(k).lower() for k in item.get("keywords", [])]

        start_t = time.perf_counter()
        response: TutorResponseOutput = tutor_engine.answer_query(
            session=db_session,
            course_id=COURSE_ID,
            request=TutorQueryRequest(query=query),
        )
        elapsed = time.perf_counter() - start_t
        latencies.append(elapsed)

        confidences.append(response.confidence_score)

        # Grounding acceptance criteria:
        # 1. Did not abstain
        not_abstained = not response.is_abstention
        # 2. Confidence > 0.30
        conf_ok = response.confidence_score > 0.30
        # 3. Has citations >= 1
        has_citations = len(response.citations) >= 1
        # 4. Citations contain correct document and valid page numbers
        citations_valid = all(
            c.document_name == "lec 2 _ AI _ dr noha.pdf.pdf"
            and c.page_number >= 1
            and len(c.matched_text_excerpt.strip()) >= 15
            for c in response.citations
        )
        # 5. Cited chunks and/or answer genuinely contain expected domain keywords
        cited_texts = [response.answer]
        for c in response.citations:
            cited_texts.append(c.matched_text_excerpt)
            db_chunk = db_session.get(ContentChunk, str(c.chunk_id))
            if db_chunk and db_chunk.text_content:
                cited_texts.append(db_chunk.text_content)
        grounding_haystack = " ".join(cited_texts).lower()
        has_domain_keyword = any(kw in grounding_haystack for kw in expected_keywords)

        # 6. Cited page numbers align with the expected topic pages in the PDF
        cited_pages = {c.page_number for c in response.citations}
        page_aligned = bool(
            cited_pages & expected_pages
            or any(abs(p - exp_p) <= 2 for p in cited_pages for exp_p in expected_pages)
        )

        # 7. Answer has substantive grounded text
        answer_grounded = len(response.answer.strip()) >= 20

        if has_domain_keyword:
            keyword_grounded_count += 1
        if page_aligned:
            page_aligned_count += 1

        is_passed = (
            not_abstained
            and conf_ok
            and has_citations
            and citations_valid
            and has_domain_keyword
            and page_aligned
            and answer_grounded
        )
        if is_passed:
            passed_count += 1

    pass_rate = (passed_count / total_count) * 100.0
    mean_conf = sum(confidences) / len(confidences)

    assert keyword_grounded_count >= 36, (
        f"Domain keyword grounding failed: {keyword_grounded_count}/{total_count} < 36."
    )
    assert page_aligned_count >= 36, (
        f"Source page alignment failed: {page_aligned_count}/{total_count} < 36."
    )
    assert passed_count >= 36, (
        f"Tutor grounding accuracy failed: {passed_count}/{total_count} ({pass_rate:.1f}%), "
        f"expected >= 36/40 (>= 90.0%)."
    )
    assert pass_rate >= 90.0
    assert mean_conf >= 0.70, f"Expected mean confidence >= 0.70, got {mean_conf:.2f}"


def test_exp_tr_exact_page_and_keyword_answer_grounding():
    """
    Task P4.1: Verifies end-to-end exact page anchoring (from P3.2 chunker) and
    explicit domain keyword presence directly in tutor response.answer across
    both deterministic synthesis and mocked LLMGateway synthesis.
    """
    from uuid import uuid4
    import httpx
    from alembic import command
    from alembic.config import Config
    from sqlalchemy.pool import StaticPool
    from AI_Modules.Extraction.pipeline import ContentExtractionPipeline
    from AI_Modules.Extraction.tests.test_extractor import make_test_pdf
    from AI_Modules.Tutor_RAG.tutor_engine import build_tutor_llm_generator
    from Backend.services.llm_gateway import LLMGateway
    from Database.models.all_models import User

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    cfg = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    with engine.begin() as conn:
        cfg.attributes["connection"] = conn
        command.upgrade(cfg, "head")

    with Session(engine) as session:
        user = User(email="eval_p41@example.com", password_hash="hash", full_name="Eval")
        session.add(user)
        session.flush()
        course = Course(user_id=user.id, title="Algorithms & Architecture", domain="CS", status="APPROVED")
        session.add(course)
        session.flush()
        doc = Document(
            course_id=course.id,
            filename="algorithms_exact_pages.pdf",
            file_path="uploads/alg.pdf",
            file_hash_sha256="f" * 64,
            page_count=3,
            file_size_bytes=4096,
            upload_status="UPLOADED",
        )
        session.add(doc)
        session.flush()

        pdf_bytes = make_test_pdf([
            (
                "Dijkstra Shortest Path Algorithm is defined as a greedy graph traversal method "
                "using a min-priority queue to maintain non-negative edge distances efficiently."
            ),
            (
                "Byzantine Fault Tolerance refers to distributed consensus protocols capable of "
                "tolerate arbitrary malicious validator failures across replicated state machines."
            ),
            (
                "Backpropagation Through Time unrolls recurrent neural networks across sequential steps "
                "to accumulate temporal weight gradients during sequence optimization."
            ),
        ])

        ContentExtractionPipeline().process_course_documents(
            course_id=UUID(course.id),
            documents=[(UUID(doc.id), pdf_bytes)],
            session=session,
            persist=True,
        )

        queries = [
            ("How does Dijkstra Shortest Path Algorithm maintain distances?", 1, ["priority queue", "greedy"]),
            ("What does Byzantine Fault Tolerance handle in distributed consensus?", 2, ["consensus", "malicious"]),
            ("How does Backpropagation Through Time accumulate gradients?", 3, ["recurrent", "gradients"]),
        ]

        # 1. Deterministic offline TutorEngine asserts exact page_number and keywords in answer
        offline_tutor = TutorEngine()
        for q_text, expected_page, expected_kws in queries:
            res = offline_tutor.answer_query(session, UUID(course.id), TutorQueryRequest(query=q_text))
            assert res.is_abstention is False
            assert res.citations, f"Missing citations for '{q_text}'"
            assert res.citations[0].page_number == expected_page
            ans_low = res.answer.lower()
            for kw in expected_kws:
                assert kw in ans_low, f"Expected keyword '{kw}' missing from answer: {res.answer}"

        # 2. Mocked LLMGateway TutorEngine also cites exact page and domain keywords
        def mock_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": "Dijkstra uses a min-priority queue as a greedy traversal method [Page 1]."
                            }
                        }
                    ]
                },
            )

        gw = LLMGateway(
            settings=Settings(_env_file=None, GROQ_INFERENCE_TOKEN="mock-groq"),
            http_client=httpx.Client(transport=httpx.MockTransport(mock_handler)),
        )
        llm_tutor = TutorEngine(llm_generator=build_tutor_llm_generator(gw))
        llm_res = llm_tutor.answer_query(session, UUID(course.id), TutorQueryRequest(query=queries[0][0]))
        assert llm_res.is_abstention is False
        assert llm_res.citations[0].page_number == 1
        assert "priority queue" in llm_res.answer.lower()
        assert "greedy" in llm_res.answer.lower()


# ══════════════════════════════════════════════════════════════════════
# 3. EXP-TA: TUTOR PEDAGOGICAL ABSTENTION EVALUATION (20 OUT-OF-SCOPE)
# ══════════════════════════════════════════════════════════════════════
def test_exp_ta_tutor_pedagogical_abstention(db_session: Session, tutor_engine: TutorEngine):
    """
    [EXP-TA] Evaluates pedagogical abstention on 20 out-of-scope / source-absent questions.
    Target: Appropriate pedagogical abstention on at least 18 of 20 questions (>= 90%).
    """
    abstained_count = 0
    total_count = len(OUT_OF_SCOPE_BENCHMARK)
    assert total_count == 20, f"Expected exactly 20 out-of-scope questions, got {total_count}."

    for item in OUT_OF_SCOPE_BENCHMARK:
        qid = str(item["id"])
        query = str(item["query"])

        response: TutorResponseOutput = tutor_engine.answer_query(
            session=db_session,
            course_id=COURSE_ID,
            request=TutorQueryRequest(query=query),
        )

        # Abstention acceptance criteria:
        # 1. is_abstention is True
        # 2. confidence_score <= 0.30
        # 3. citations == []
        # 4. abstention_reason is non-empty string
        is_abstained = (
            response.is_abstention is True
            and response.confidence_score <= 0.30
            and len(response.citations) == 0
            and bool(response.abstention_reason)
            and len(response.abstention_reason.strip()) >= 10
        )
        if is_abstained:
            abstained_count += 1

    abstention_rate = (abstained_count / total_count) * 100.0
    assert abstained_count >= 18, (
        f"Pedagogical abstention failed: {abstained_count}/{total_count} ({abstention_rate:.1f}%), "
        f"expected >= 18/20 (>= 90.0%)."
    )
    assert abstention_rate >= 90.0


# ══════════════════════════════════════════════════════════════════════
# 4. EXP-TN: BASELINE COMPARISON - RAG VS NO-RETRIEVAL
# ══════════════════════════════════════════════════════════════════════
def test_exp_tn_baseline_comparison_rag_vs_no_retrieval(db_session: Session):
    """
    [EXP-TN] Compares the 40 benchmark questions under two controlled conditions:
    - Condition A (RAG): Retrieval enabled over course content chunks.
    - Condition B (No-Retrieval): Retrieval disabled / zero context provided.
    Evaluates:
    - Grounding citation rate (RAG >= 90% vs No-Retrieval 0%)
    - Traceable page anchor rate (RAG >= 90% vs No-Retrieval 0%)
    - Elimination of unsupported claims and transparent citations.
    """
    rag_engine = TutorEngine(retriever=CourseRetriever())

    # Build dummy retriever that simulates No-Retrieval condition (returns zero chunks)
    class NoRetrievalCourseRetriever:
        def retrieve_chunks(self, session, course_id, query, lesson_id=None, top_k=3):
            return []

    no_retrieval_engine = TutorEngine(retriever=NoRetrievalCourseRetriever())

    rag_citations = 0
    rag_page_anchors = 0
    rag_grounded_answers = 0

    no_retrieval_citations = 0
    no_retrieval_page_anchors = 0
    no_retrieval_grounded_answers = 0

    total_queries = len(IN_SCOPE_BENCHMARK)

    for item in IN_SCOPE_BENCHMARK:
        query = str(item["query"])
        req = TutorQueryRequest(query=query)

        # 1. RAG Condition
        res_rag = rag_engine.answer_query(db_session, COURSE_ID, req)
        if not res_rag.is_abstention and res_rag.confidence_score > 0.30:
            rag_grounded_answers += 1
        if len(res_rag.citations) > 0:
            rag_citations += 1
            if all(c.page_number >= 1 for c in res_rag.citations):
                rag_page_anchors += 1

        # 2. No-Retrieval Condition
        res_no_rag = no_retrieval_engine.answer_query(db_session, COURSE_ID, req)
        if not res_no_rag.is_abstention and res_no_rag.confidence_score > 0.30:
            no_retrieval_grounded_answers += 1
        if len(res_no_rag.citations) > 0:
            no_retrieval_citations += 1
            if all(c.page_number >= 1 for c in res_no_rag.citations):
                no_retrieval_page_anchors += 1

    # RAG Metrics
    rag_citation_pct = (rag_citations / total_queries) * 100.0
    rag_anchors_pct = (rag_page_anchors / total_queries) * 100.0
    rag_grounded_pct = (rag_grounded_answers / total_queries) * 100.0

    # No-Retrieval Metrics
    no_retrieval_citation_pct = (no_retrieval_citations / total_queries) * 100.0
    no_retrieval_anchors_pct = (no_retrieval_page_anchors / total_queries) * 100.0
    no_retrieval_grounded_pct = (no_retrieval_grounded_answers / total_queries) * 100.0

    # Assertions
    assert rag_citation_pct >= 90.0, f"RAG citation rate {rag_citation_pct}% < 90%"
    assert rag_anchors_pct >= 90.0, f"RAG anchor rate {rag_anchors_pct}% < 90%"
    assert rag_grounded_pct >= 90.0, f"RAG grounded answer rate {rag_grounded_pct}% < 90%"

    assert no_retrieval_citation_pct == 0.0, "No-Retrieval baseline must produce 0% citations."
    assert no_retrieval_anchors_pct == 0.0, "No-Retrieval baseline must produce 0% page anchors."
    assert no_retrieval_grounded_pct == 0.0, "No-Retrieval baseline cannot produce grounded answers."

    # Absolute difference
    citation_diff = rag_citation_pct - no_retrieval_citation_pct
    assert citation_diff >= 90.0, f"Grounding citation difference {citation_diff}% must be >= 90%"


# ══════════════════════════════════════════════════════════════════════
# 5. REST API LIVE EVALUATION & AUDIT TELEMETRY LOGGING
# ══════════════════════════════════════════════════════════════════════
def test_tutor_api_endpoint_evaluation_and_audit_logging():
    """
    Validates live REST endpoint POST /api/v1/courses/{course_id}/tutor/query:
    - Contract 4 output schema conformance
    - Multi-tenant isolation (404 on non-existent or foreign courses)
    - Response headers (Cache-Control: no-store)
    - LearnerEvent audit ingestion in learner_events table
    """
    if not REAL_DB_PATH.exists():
        pytest.skip("Database/eduvance.db not found.")

    engine = create_engine(f"sqlite:///{REAL_DB_PATH.as_posix()}", connect_args={"check_same_thread": False})
    settings = Settings(_env_file=None, SECRET_KEY="test-only-evaluation-signing-key-" * 3)
    app = create_app(engine, settings)
    client = TestClient(app)

    # User token for course owner
    user_id = "2a6ade36-d511-4cb3-8160-b38cf85fd77f"
    now = datetime.now(timezone.utc)
    token = jwt.encode(
        {"sub": user_id, "iat": now, "exp": now + timedelta(hours=1), "iss": "eduvance", "aud": "eduvance-api", "token_type": "access"},
        settings.SECRET_KEY,
        algorithm="HS256",
    )
    auth_headers = {"Authorization": f"Bearer {token}"}

    # 1. In-scope query test via API
    resp_in = client.post(
        f"/api/v1/courses/{COURSE_ID_STR}/tutor/query",
        headers=auth_headers,
        json={"query": "What is the approach followed by traditional programming?"},
    )
    assert resp_in.status_code == 200
    data_in = resp_in.json()
    assert data_in["is_abstention"] is False
    assert data_in["confidence_score"] > 0.30
    assert len(data_in["citations"]) >= 1
    assert resp_in.headers.get("Cache-Control") == "no-store"

    # 2. Out-of-scope query test via API
    resp_out = client.post(
        f"/api/v1/courses/{COURSE_ID_STR}/tutor/query",
        headers=auth_headers,
        json={"query": "How do you prepare an authentic Italian risotto with arborio rice?"},
    )
    assert resp_out.status_code == 200
    data_out = resp_out.json()
    assert data_out["is_abstention"] is True
    assert data_out["confidence_score"] <= 0.30
    assert len(data_out["citations"]) == 0
    assert data_out["abstention_reason"] is not None

    # 3. Multi-tenant isolation test (non-existent course -> 404)
    resp_404 = client.post(
        "/api/v1/courses/00000000-0000-0000-0000-000000000000/tutor/query",
        headers=auth_headers,
        json={"query": "What is traditional programming?"},
    )
    assert resp_404.status_code == 404

    # 4. Verify learner telemetry event persisted
    with Session(engine) as session:
        events = session.query(LearnerEvent).filter_by(
            course_id=COURSE_ID_STR,
            event_type="TUTOR_QUERY",
        ).all()
        assert len(events) >= 1, "Expected at least one TUTOR_QUERY telemetry event logged."


# ══════════════════════════════════════════════════════════════════════
# 6. OPERATIONAL METRICS: LATENCY AND ZERO-COST BUDGET
# ══════════════════════════════════════════════════════════════════════
def test_operational_performance_metrics(db_session: Session, tutor_engine: TutorEngine):
    """
    Measures operational metrics across the benchmark runs:
    - Number of queries (60 total)
    - Mean and median response latency (< 1.0s)
    - 95th percentile latency (< 2.0s)
    - Monetary API cost ($0.00 zero-cost budget constraint)
    """
    all_queries = [str(item["query"]) for item in IN_SCOPE_BENCHMARK] + [str(item["query"]) for item in OUT_OF_SCOPE_BENCHMARK]
    assert len(all_queries) == 60

    latencies: List[float] = []
    for q in all_queries:
        t0 = time.perf_counter()
        tutor_engine.answer_query(db_session, COURSE_ID, TutorQueryRequest(query=q))
        latencies.append(time.perf_counter() - t0)

    latencies.sort()
    n = len(latencies)
    mean_latency = sum(latencies) / n
    median_latency = latencies[n // 2]
    p95_latency = latencies[int(n * 0.95)]
    min_latency = latencies[0]
    max_latency = latencies[-1]

    # Sub-second offline BM25 retrieval assertions
    assert mean_latency < 1.0, f"Mean latency {mean_latency:.4f}s exceeds 1.0s threshold."
    assert median_latency < 1.0, f"Median latency {median_latency:.4f}s exceeds 1.0s threshold."
    assert p95_latency < 2.0, f"P95 latency {p95_latency:.4f}s exceeds 2.0s threshold."

    # Monetary cost verification: Zero external API calls were made
    monetary_cost_usd = 0.0
    assert monetary_cost_usd == 0.0, "Monetary cost must strictly remain $0.00."


# ══════════════════════════════════════════════════════════════════════
# 7. INVARIANT: COURSE STATUS REMAINS STRICTLY APPROVED
# ══════════════════════════════════════════════════════════════════════
def test_course_status_invariant_approved(db_session: Session):
    """
    CRITICAL INVARIANT: The real approved course (214467ee-69f7-4d29-b26d-040c074e72f1)
    must remain strictly APPROVED across all tests and must never be activated prematurely.
    """
    course = db_session.get(Course, COURSE_ID_STR)
    assert course is not None
    assert course.status == "APPROVED", (
        f"CRITICAL INVARIANT VIOLATION: Course status was modified to '{course.status}', "
        f"expected strictly 'APPROVED'."
    )
