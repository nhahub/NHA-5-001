"""
Eduvance AI - Complete SQLAlchemy 2.0 ORM Models

Implements all 14 relational entities specified in WBS 2.1 Section 7.
Every model uses UUID primary keys and strict foreign-key cascades to
guarantee end-to-end source traceability from content chunks through
lessons, quizzes, and tutor responses.

Reference: WBS 2.1 Sections 6-7 (ERD & Table Specifications)
Owner: Member 1 (Project Manager & Backend/Deployment Engineer)
"""

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.types import JSON
from sqlalchemy.orm import relationship

from Database.session import Base


# ── Helper: UTC Timestamp ─────────────────────────────────────────────
def _utcnow():
    return datetime.now(timezone.utc)


def _new_uuid():
    return str(uuid.uuid4())


# ══════════════════════════════════════════════════════════════════════
# 7.1  USERS
# ══════════════════════════════════════════════════════════════════════
class User(Base):
    __tablename__ = "users"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    email = Column(String(255), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    full_name = Column(String(150), nullable=False)
    role = Column(String(30), nullable=False, default="LEARNER")  # LEARNER | INSTRUCTOR | ADMIN
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    # Relationships
    courses = relationship("Course", back_populates="owner", cascade="all, delete-orphan")
    learner_events = relationship("LearnerEvent", back_populates="user", cascade="all, delete-orphan")
    lesson_progress = relationship("LessonProgress", back_populates="user", cascade="all, delete-orphan")
    concept_mastery = relationship("ConceptMastery", back_populates="user", cascade="all, delete-orphan")


# ══════════════════════════════════════════════════════════════════════
# 7.2  COURSES
# ══════════════════════════════════════════════════════════════════════
class Course(Base):
    __tablename__ = "courses"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    user_id = Column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    title = Column(String(255), nullable=False)
    description = Column(Text, nullable=True)
    domain = Column(String(100), nullable=False)
    status = Column(String(30), nullable=False, default="DRAFT")
    # Status values: DRAFT | EXTRACTING | EXTRACTED | DESIGNING_COURSE |
    #   APPROVED | GENERATING_ASSETS | ACTIVE | FAILED
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow)

    # Relationships
    owner = relationship("User", back_populates="courses")
    documents = relationship("Document", back_populates="course", cascade="all, delete-orphan")
    modules = relationship("Module", back_populates="course", cascade="all, delete-orphan")
    concepts = relationship("Concept", back_populates="course", cascade="all, delete-orphan")
    workflow_tasks = relationship("WorkflowTask", back_populates="course", cascade="all, delete-orphan")
    learner_events = relationship("LearnerEvent", back_populates="course", cascade="all, delete-orphan")


# ══════════════════════════════════════════════════════════════════════
# 7.3  DOCUMENTS
# ══════════════════════════════════════════════════════════════════════
class Document(Base):
    __tablename__ = "documents"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    course_id = Column(String(36), ForeignKey("courses.id", ondelete="CASCADE"), nullable=False, index=True)
    filename = Column(String(255), nullable=False)
    file_path = Column(Text, nullable=False)
    file_hash_sha256 = Column(String(64), nullable=False)
    page_count = Column(Integer, nullable=False)
    file_size_bytes = Column(Integer, nullable=False)
    upload_status = Column(String(30), nullable=False, default="UPLOADED")  # UPLOADED | EXTRACTED | FAILED
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    # Relationships
    course = relationship("Course", back_populates="documents")
    chunks = relationship("ContentChunk", back_populates="document", cascade="all, delete-orphan")


# ══════════════════════════════════════════════════════════════════════
# SOURCE REVISION HISTORY
# ══════════════════════════════════════════════════════════════════════
class DocumentRevision(Base):
    """Immutable source snapshots; pending revisions do not alter live citations."""
    __tablename__ = "document_revisions"
    __table_args__ = (UniqueConstraint("document_id", "version_number", name="uq_document_revision"),)

    id = Column(String(36), primary_key=True, default=_new_uuid)
    document_id = Column(String(36), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    version_number = Column(Integer, nullable=False)
    state = Column(String(20), nullable=False)  # ACTIVE | ARCHIVED | PENDING | SUPERSEDED
    filename = Column(String(255), nullable=False)
    file_path = Column(Text, nullable=False)
    file_hash_sha256 = Column(String(64), nullable=False)
    page_count = Column(Integer, nullable=False)
    file_size_bytes = Column(Integer, nullable=False)
    affected_lesson_ids = Column(JSON, nullable=False, default=list)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)


# 7.4 CONTENT CHUNKS
class ContentChunk(Base):
    __tablename__ = "content_chunks"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    document_id = Column(String(36), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    chunk_index = Column(Integer, nullable=False)
    page_number = Column(Integer, nullable=False)
    text_content = Column(Text, nullable=False)
    token_count = Column(Integer, nullable=False)
    embedding_id = Column(String(100), nullable=True)
    metadata_json = Column(JSON, default=dict)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    # Relationships
    document = relationship("Document", back_populates="chunks")
    quiz_questions = relationship("QuizQuestion", back_populates="source_chunk")
    embedding = relationship("ChunkEmbedding", back_populates="chunk", uselist=False, cascade="all, delete-orphan")


class ChunkEmbedding(Base):
    """Dense vector embedding stored per chunk for isolated hybrid RAG search."""
    __tablename__ = "chunk_embeddings"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    chunk_id = Column(String(36), ForeignKey("content_chunks.id", ondelete="CASCADE"), nullable=False, unique=True, index=True)
    course_id = Column(String(36), ForeignKey("courses.id", ondelete="CASCADE"), nullable=False, index=True)
    document_id = Column(String(36), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    page_number = Column(Integer, nullable=False)
    embedding_provider = Column(String(40), nullable=False)
    embedding_model = Column(String(120), nullable=False)
    dimensions = Column(Integer, nullable=False)
    vector_blob = Column(LargeBinary, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    chunk = relationship("ContentChunk", back_populates="embedding")


# ══════════════════════════════════════════════════════════════════════
# 7.5  CONCEPTS
# ══════════════════════════════════════════════════════════════════════
class Concept(Base):
    __tablename__ = "concepts"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    course_id = Column(String(36), ForeignKey("courses.id", ondelete="CASCADE"), nullable=False, index=True)
    name = Column(String(150), nullable=False)
    description = Column(Text, nullable=False)
    difficulty = Column(String(20), default="BEGINNER")  # BEGINNER | INTERMEDIATE | ADVANCED
    prerequisite_concept_ids = Column(JSON, default=list)
    source_chunk_ids = Column(JSON, default=list)

    # Relationships
    course = relationship("Course", back_populates="concepts")
    quiz_questions = relationship("QuizQuestion", back_populates="target_concept")
    concept_mastery = relationship("ConceptMastery", back_populates="concept", cascade="all, delete-orphan")


# ══════════════════════════════════════════════════════════════════════
# 7.6  MODULES
# ══════════════════════════════════════════════════════════════════════
class Module(Base):
    __tablename__ = "modules"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    course_id = Column(String(36), ForeignKey("courses.id", ondelete="CASCADE"), nullable=False, index=True)
    title = Column(String(255), nullable=False)
    sequence_order = Column(Integer, nullable=False)
    description = Column(Text, nullable=True)

    # Relationships
    course = relationship("Course", back_populates="modules")
    lessons = relationship("Lesson", back_populates="module", cascade="all, delete-orphan")


# ══════════════════════════════════════════════════════════════════════
# 7.7  LESSONS
# ══════════════════════════════════════════════════════════════════════
class Lesson(Base):
    __tablename__ = "lessons"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    module_id = Column(String(36), ForeignKey("modules.id", ondelete="CASCADE"), nullable=False, index=True)
    title = Column(String(255), nullable=False)
    sequence_order = Column(Integer, nullable=False)
    estimated_minutes = Column(Integer, default=10)
    learning_objectives = Column(JSON, nullable=False, default=list)
    target_concept_ids = Column(JSON, nullable=False, default=list)
    source_chunk_ids = Column(JSON, nullable=False, default=list)

    # Relationships
    module = relationship("Module", back_populates="lessons")
    video_asset = relationship("VideoAsset", back_populates="lesson", uselist=False, cascade="all, delete-orphan")
    quiz = relationship("Quiz", back_populates="lesson", uselist=False, cascade="all, delete-orphan")
    practical_exercises = relationship("PracticalExercise", back_populates="lesson", cascade="all, delete-orphan")
    lesson_progress = relationship("LessonProgress", back_populates="lesson", cascade="all, delete-orphan")
    learner_events = relationship("LearnerEvent", back_populates="lesson")


# ══════════════════════════════════════════════════════════════════════
# 7.8  VIDEO ASSETS
# ══════════════════════════════════════════════════════════════════════
class VideoAsset(Base):
    __tablename__ = "video_assets"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    lesson_id = Column(String(36), ForeignKey("lessons.id", ondelete="CASCADE"), nullable=False, unique=True)
    script_json = Column(JSON, nullable=False)
    slide_deck_json = Column(JSON, nullable=False)
    audio_path = Column(Text, nullable=True)
    srt_subtitles_path = Column(Text, nullable=True)
    video_path = Column(Text, nullable=True)
    duration_seconds = Column(Integer, default=0)
    generation_status = Column(String(30), default="PENDING")  # PENDING | PROCESSING | COMPLETED | FAILED
    error_message = Column(Text, nullable=True)

    # Relationships
    lesson = relationship("Lesson", back_populates="video_asset")


# ══════════════════════════════════════════════════════════════════════
# 7.9  QUIZZES & QUIZ QUESTIONS
# ══════════════════════════════════════════════════════════════════════
class Quiz(Base):
    __tablename__ = "quizzes"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    lesson_id = Column(String(36), ForeignKey("lessons.id", ondelete="CASCADE"), nullable=False, unique=True)
    passing_score = Column(Integer, default=70)

    # Relationships
    lesson = relationship("Lesson", back_populates="quiz")
    questions = relationship("QuizQuestion", back_populates="quiz", cascade="all, delete-orphan")


class QuizQuestion(Base):
    __tablename__ = "quiz_questions"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    quiz_id = Column(String(36), ForeignKey("quizzes.id", ondelete="CASCADE"), nullable=False, index=True)
    question_text = Column(Text, nullable=False)
    question_type = Column(String(20), nullable=False)  # MCQ | TRUE_FALSE
    options = Column(JSON, nullable=False)
    correct_answer = Column(Text, nullable=False)
    explanation = Column(Text, nullable=False)
    target_concept_id = Column(String(36), ForeignKey("concepts.id", ondelete="SET NULL"), nullable=True)
    source_chunk_id = Column(String(36), ForeignKey("content_chunks.id", ondelete="SET NULL"), nullable=True)
    sequence_order = Column(Integer, nullable=False)

    # Relationships
    quiz = relationship("Quiz", back_populates="questions")
    target_concept = relationship("Concept", back_populates="quiz_questions")
    source_chunk = relationship("ContentChunk", back_populates="quiz_questions")


# ══════════════════════════════════════════════════════════════════════
# 7.10  PRACTICAL EXERCISES
# ══════════════════════════════════════════════════════════════════════
class PracticalExercise(Base):
    __tablename__ = "practical_exercises"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    lesson_id = Column(String(36), ForeignKey("lessons.id", ondelete="CASCADE"), nullable=False, index=True)
    prompt = Column(Text, nullable=False)
    deliverable_description = Column(Text, nullable=False)
    starter_template = Column(Text, nullable=True)
    rubric_criteria = Column(JSON, nullable=False)

    # Relationships
    lesson = relationship("Lesson", back_populates="practical_exercises")


# ══════════════════════════════════════════════════════════════════════
# 7.12  LEARNER EVENTS (Immutable append-only audit log)
# ══════════════════════════════════════════════════════════════════════
class LearnerEvent(Base):
    __tablename__ = "learner_events"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    user_id = Column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    course_id = Column(String(36), ForeignKey("courses.id", ondelete="CASCADE"), nullable=False, index=True)
    lesson_id = Column(String(36), ForeignKey("lessons.id", ondelete="SET NULL"), nullable=True)
    event_type = Column(String(50), nullable=False)
    # Event types: VIDEO_WATCHED | TUTOR_QUERY | QUIZ_ATTEMPT | REVISION_CLICKED
    payload = Column(JSON, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    # Relationships
    user = relationship("User", back_populates="learner_events")
    course = relationship("Course", back_populates="learner_events")
    lesson = relationship("Lesson", back_populates="learner_events")


# ══════════════════════════════════════════════════════════════════════
# 7.13  LESSON PROGRESS & CONCEPT MASTERY
# ══════════════════════════════════════════════════════════════════════
class LessonProgress(Base):
    __tablename__ = "lesson_progress"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    user_id = Column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    lesson_id = Column(String(36), ForeignKey("lessons.id", ondelete="CASCADE"), nullable=False, index=True)
    status = Column(String(20), nullable=False, default="NOT_STARTED")
    # NOT_STARTED | IN_PROGRESS | COMPLETED
    video_completed = Column(Boolean, default=False)
    quiz_completed = Column(Boolean, default=False)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow)

    # Relationships
    user = relationship("User", back_populates="lesson_progress")
    lesson = relationship("Lesson", back_populates="lesson_progress")


class ConceptMastery(Base):
    __tablename__ = "concept_mastery"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    user_id = Column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    concept_id = Column(String(36), ForeignKey("concepts.id", ondelete="CASCADE"), nullable=False, index=True)
    mastery_score = Column(Float, default=0.0)
    needs_revision = Column(Boolean, default=False)
    last_evaluated_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    # Relationships
    user = relationship("User", back_populates="concept_mastery")
    concept = relationship("Concept", back_populates="concept_mastery")


# ══════════════════════════════════════════════════════════════════════
# 7.14  WORKFLOW TASKS (Async job tracking with retry policy)
# ══════════════════════════════════════════════════════════════════════
class WorkflowTask(Base):
    __tablename__ = "workflow_tasks"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    course_id = Column(String(36), ForeignKey("courses.id", ondelete="CASCADE"), nullable=False, index=True)
    task_type = Column(String(50), nullable=False)
    # EXTRACTION | COURSE_DESIGN | VIDEO_GEN | QUIZ_GEN | RAG_INDEX
    status = Column(String(30), nullable=False, default="PENDING")
    # PENDING | RUNNING | COMPLETED | FAILED
    retry_count = Column(Integer, default=0)
    error_log = Column(Text, nullable=True)
    started_at = Column(DateTime(timezone=True), nullable=True)
    completed_at = Column(DateTime(timezone=True), nullable=True)

    # Relationships
    course = relationship("Course", back_populates="workflow_tasks")


# ══════════════════════════════════════════════════════════════════════
# 7.15  V2 AGENT / EXTRACTION / VERSIONING / CHECKPOINT TABLES (T04)
# ══════════════════════════════════════════════════════════════════════
class DocumentPage(Base):
    """Per-page extraction provenance, OCR quality indicators, and manual corrections."""
    __tablename__ = "document_pages"
    __table_args__ = (
        UniqueConstraint("document_id", "source_version", "page_number", name="uq_doc_page_version"),
    )

    id = Column(String(36), primary_key=True, default=_new_uuid)
    document_id = Column(String(36), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    source_version = Column(Integer, nullable=False, default=1)
    page_number = Column(Integer, nullable=False)
    extraction_method = Column(String(30), nullable=False)  # NATIVE | OCR | MIXED | BLANK
    page_classification = Column(String(30), nullable=False)  # native | ocr | mixed | sparse_native | blank | uncertain
    engine_name = Column(String(60), nullable=True)
    engine_version = Column(String(60), nullable=True)
    extracted_text = Column(Text, nullable=False, default="")
    refined_text = Column(Text, nullable=True)
    corrected_text = Column(Text, nullable=True)
    char_count = Column(Integer, nullable=False, default=0)
    word_count = Column(Integer, nullable=False, default=0)
    confidence = Column(Float, nullable=True)
    needs_review = Column(Boolean, nullable=False, default=False)
    bounding_boxes_json = Column(JSON, nullable=True)
    quality_flags_json = Column(JSON, nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow)

    document = relationship("Document")


class LessonVersion(Base):
    """Versioned, reviewed structured lesson study material and model provenance."""
    __tablename__ = "lesson_versions"
    __table_args__ = (
        UniqueConstraint("lesson_id", "version_number", name="uq_lesson_version_number"),
    )

    id = Column(String(36), primary_key=True, default=_new_uuid)
    lesson_id = Column(String(36), ForeignKey("lessons.id", ondelete="CASCADE"), nullable=False, index=True)
    version_number = Column(Integer, nullable=False, default=1)
    status = Column(String(30), nullable=False, default="DRAFT")  # DRAFT | REVIEWED | APPROVED | NEEDS_REVIEW | FAILED | STALE
    title = Column(String(255), nullable=False)
    prerequisites_json = Column(JSON, nullable=False, default=list)
    estimated_minutes = Column(Integer, nullable=False, default=10)
    objectives_json = Column(JSON, nullable=False, default=list)
    content_markdown = Column(Text, nullable=False, default="")
    structured_sections_json = Column(JSON, nullable=False, default=list)
    source_refs_json = Column(JSON, nullable=False, default=list)
    model_provider = Column(String(60), nullable=True)
    model_name = Column(String(120), nullable=True)
    prompt_version = Column(String(60), nullable=True)
    fallback_used = Column(Boolean, nullable=False, default=False)
    fallback_reason = Column(Text, nullable=True)
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    lesson = relationship("Lesson")


class ProcessingJob(Base):
    """Resumable worker job coordinator state with idempotency, cancellation, and progress."""
    __tablename__ = "processing_jobs"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    course_id = Column(String(36), ForeignKey("courses.id", ondelete="CASCADE"), nullable=False, index=True)
    user_id = Column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    lesson_id = Column(String(36), ForeignKey("lessons.id", ondelete="SET NULL"), nullable=True, index=True)
    job_type = Column(String(40), nullable=False)  # EXTRACTION | COURSE_DESIGN | LESSON_WRITING | VIDEO_GEN | ASSESSMENT_GEN
    status = Column(String(30), nullable=False, default="QUEUED")  # QUEUED | RUNNING | PAUSED_FOR_APPROVAL | COMPLETED | FAILED | CANCELLED
    idempotency_key = Column(String(128), nullable=True, index=True)
    checkpoint_thread_id = Column(String(128), nullable=True, index=True)
    total_units = Column(Integer, nullable=False, default=0)
    completed_units = Column(Integer, nullable=False, default=0)
    current_stage = Column(String(80), nullable=True)
    cancel_requested = Column(Boolean, nullable=False, default=False)
    retry_count = Column(Integer, nullable=False, default=0)
    max_retries = Column(Integer, nullable=False, default=2)
    payload_json = Column(JSON, nullable=False, default=dict)
    result_summary_json = Column(JSON, nullable=False, default=dict)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)
    started_at = Column(DateTime(timezone=True), nullable=True)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow)
    completed_at = Column(DateTime(timezone=True), nullable=True)

    course = relationship("Course")
    user = relationship("User")
    lesson = relationship("Lesson")


class GraphCheckpointRef(Base):
    """Durable mapping between LangGraph SqliteSaver threads and domain entities."""
    __tablename__ = "graph_checkpoints"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    thread_id = Column(String(128), nullable=False, unique=True, index=True)
    checkpoint_ns = Column(String(128), nullable=False, default="")
    last_checkpoint_id = Column(String(128), nullable=True)
    user_id = Column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    course_id = Column(String(36), ForeignKey("courses.id", ondelete="CASCADE"), nullable=False, index=True)
    job_id = Column(String(36), ForeignKey("processing_jobs.id", ondelete="SET NULL"), nullable=True, index=True)
    lesson_version_id = Column(String(36), ForeignKey("lesson_versions.id", ondelete="SET NULL"), nullable=True)
    graph_name = Column(String(60), nullable=False)  # course_workflow | lesson_writer | tutor_rag | assessment
    status = Column(String(30), nullable=False, default="ACTIVE")  # ACTIVE | INTERRUPTED | RESUMED | COMPLETED | FAILED
    interrupt_payload_json = Column(JSON, nullable=True)
    checkpoint_backend = Column(String(60), nullable=False, default="sqlite_saver")
    checkpoint_db_path = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow)

    user = relationship("User")
    course = relationship("Course")
    job = relationship("ProcessingJob")
    lesson_version = relationship("LessonVersion")


class AIRun(Base):
    """Correlated LangChain model/tool execution trace linked to LangGraph and jobs."""
    __tablename__ = "ai_runs"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    course_id = Column(String(36), ForeignKey("courses.id", ondelete="CASCADE"), nullable=False, index=True)
    user_id = Column(String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    job_id = Column(String(36), ForeignKey("processing_jobs.id", ondelete="SET NULL"), nullable=True, index=True)
    checkpoint_ref_id = Column(String(36), ForeignKey("graph_checkpoints.id", ondelete="SET NULL"), nullable=True)
    lesson_version_id = Column(String(36), ForeignKey("lesson_versions.id", ondelete="SET NULL"), nullable=True)
    agent_role = Column(String(50), nullable=False)
    node_name = Column(String(80), nullable=True)
    provider = Column(String(40), nullable=False)
    model = Column(String(120), nullable=False)
    prompt_version = Column(String(60), nullable=True)
    inference_policy = Column(String(40), nullable=False, default="cloud_with_local_fallback")
    fallback_used = Column(Boolean, nullable=False, default=False)
    fallback_reason = Column(Text, nullable=True)
    tool_calls_json = Column(JSON, nullable=False, default=list)
    usage_json = Column(JSON, nullable=False, default=dict)
    duration_ms = Column(Integer, nullable=False, default=0)
    status = Column(String(30), nullable=False, default="SUCCEEDED")  # SUCCEEDED | FALLBACK_SUCCEEDED | FAILED
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    course = relationship("Course")
    user = relationship("User")
    job = relationship("ProcessingJob")
    checkpoint_ref = relationship("GraphCheckpointRef")
    lesson_version = relationship("LessonVersion")


class ReviewResult(Base):
    """Structured Reviewer node outcomes and findings for outlines, lessons, and assessments."""
    __tablename__ = "review_results"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    course_id = Column(String(36), ForeignKey("courses.id", ondelete="CASCADE"), nullable=False, index=True)
    lesson_id = Column(String(36), ForeignKey("lessons.id", ondelete="CASCADE"), nullable=True, index=True)
    lesson_version_id = Column(String(36), ForeignKey("lesson_versions.id", ondelete="CASCADE"), nullable=True, index=True)
    target_type = Column(String(30), nullable=False)  # OUTLINE | LESSON | ASSESSMENT | EXTRACTION
    revision_round = Column(Integer, nullable=False, default=0)
    decision = Column(String(30), nullable=False)  # APPROVED | REVISE | NEEDS_REVIEW | REJECTED
    passed = Column(Boolean, nullable=False, default=False)
    findings_json = Column(JSON, nullable=False, default=list)
    coverage_metrics_json = Column(JSON, nullable=False, default=dict)
    reviewer_model = Column(String(120), nullable=True)
    ai_run_id = Column(String(36), ForeignKey("ai_runs.id", ondelete="SET NULL"), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    course = relationship("Course")
    lesson = relationship("Lesson")
    lesson_version = relationship("LessonVersion")
    ai_run = relationship("AIRun")


class AssetVersionLink(Base):
    """Links generated videos/assessments to specific lesson & source versions and staleness."""
    __tablename__ = "asset_version_links"

    id = Column(String(36), primary_key=True, default=_new_uuid)
    course_id = Column(String(36), ForeignKey("courses.id", ondelete="CASCADE"), nullable=False, index=True)
    lesson_id = Column(String(36), ForeignKey("lessons.id", ondelete="CASCADE"), nullable=False, index=True)
    asset_type = Column(String(30), nullable=False)  # VIDEO | QUIZ | EXERCISE
    video_asset_id = Column(String(36), ForeignKey("video_assets.id", ondelete="CASCADE"), nullable=True, index=True)
    quiz_id = Column(String(36), ForeignKey("quizzes.id", ondelete="CASCADE"), nullable=True, index=True)
    lesson_version_id = Column(String(36), ForeignKey("lesson_versions.id", ondelete="SET NULL"), nullable=True, index=True)
    source_version = Column(Integer, nullable=False, default=1)
    job_id = Column(String(36), ForeignKey("processing_jobs.id", ondelete="SET NULL"), nullable=True)
    status = Column(String(30), nullable=False, default="completed")  # not_requested | queued | running | completed | failed | stale
    is_stale = Column(Boolean, nullable=False, default=False)
    stale_reason = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow)

    course = relationship("Course")
    lesson = relationship("Lesson")
    video_asset = relationship("VideoAsset")
    quiz = relationship("Quiz")
    lesson_version = relationship("LessonVersion")
    job = relationship("ProcessingJob")

