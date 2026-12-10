"""
Eduvance AI - Typed V2 Persistence Contracts & LangGraph Checkpoint Storage (T04).

Defines pure typed Pydantic v2 contracts (free of live ORM/HTTP objects) for:
- Page-level provenance and OCR quality tracking (`PageProvenanceContract`)
- Versioned written lesson material (`LessonVersionContract`)
- Review findings and pass/revise decisions (`ReviewResultContract`)
- Resumable processing job state (`ProcessingJobContract`)
- AI run and tool-call telemetry (`AIRunContract`)
- Asset-to-lesson/source version links (`AssetVersionLinkContract`)
- Authorized LangGraph SqliteSaver checkpoint identity & storage contracts
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
import sqlite3
from tempfile import mkstemp
import os
from typing import Any, Dict, Iterator, List, Optional, Tuple
from uuid import UUID

from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import BaseModel, ConfigDict, Field


class PageClassification(str, Enum):
    NATIVE = "native"
    OCR = "ocr"
    MIXED = "mixed"
    SPARSE_NATIVE = "sparse_native"
    BLANK = "blank"
    UNCERTAIN = "uncertain"


class LessonVersionStatus(str, Enum):
    DRAFT = "DRAFT"
    REVIEWED = "REVIEWED"
    APPROVED = "APPROVED"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    FAILED = "FAILED"
    STALE = "STALE"


class ReviewDecision(str, Enum):
    APPROVED = "APPROVED"
    REVISE = "REVISE"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    REJECTED = "REJECTED"


class JobStatus(str, Enum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    PAUSED_FOR_APPROVAL = "PAUSED_FOR_APPROVAL"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class AssetLinkStatus(str, Enum):
    NOT_REQUESTED = "not_requested"
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    STALE = "stale"


class PageProvenanceContract(BaseModel):
    """Typed contract for persisted per-page extraction and OCR provenance."""

    model_config = ConfigDict(from_attributes=True)

    id: Optional[str] = None
    document_id: str
    source_version: int = Field(default=1, ge=1)
    page_number: int = Field(ge=1)
    extraction_method: str = Field(description="NATIVE | OCR | MIXED | BLANK")
    page_classification: PageClassification = PageClassification.NATIVE
    engine_name: Optional[str] = None
    engine_version: Optional[str] = None
    extracted_text: str = ""
    corrected_text: Optional[str] = None
    char_count: int = Field(default=0, ge=0)
    word_count: int = Field(default=0, ge=0)
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    needs_review: bool = False
    bounding_boxes_json: Optional[List[Dict[str, Any]]] = None
    quality_flags_json: Dict[str, Any] = Field(default_factory=dict)


class LessonSectionContract(BaseModel):
    """Typed explanation/example/aid block inside a LessonVersion."""

    heading: str = Field(min_length=2)
    explanation: str = Field(min_length=10)
    key_points: List[str] = Field(default_factory=list)
    examples: List[str] = Field(default_factory=list)
    comprehension_check: Optional[Dict[str, Any]] = None
    source_chunk_ids: List[str] = Field(default_factory=list)
    page_numbers: List[int] = Field(default_factory=list)


class LessonVersionContract(BaseModel):
    """Typed contract for persisted versioned written lesson content."""

    model_config = ConfigDict(from_attributes=True)

    id: Optional[str] = None
    lesson_id: str
    version_number: int = Field(default=1, ge=1)
    status: LessonVersionStatus = LessonVersionStatus.DRAFT
    title: str = Field(min_length=2, max_length=255)
    prerequisites_json: List[str] = Field(default_factory=list)
    estimated_minutes: int = Field(default=10, ge=1)
    objectives_json: List[str] = Field(default_factory=list)
    content_markdown: str = ""
    structured_sections_json: List[LessonSectionContract] = Field(default_factory=list)
    source_refs_json: List[Dict[str, Any]] = Field(default_factory=list)
    model_provider: Optional[str] = None
    model_name: Optional[str] = None
    prompt_version: Optional[str] = None
    fallback_used: bool = False
    fallback_reason: Optional[str] = None
    is_active: bool = True


class ReviewFindingContract(BaseModel):
    """Single actionable finding recorded by an Outline, Lesson, or Assessment Reviewer."""

    severity: str = Field(description="critical | major | minor")
    category: str = Field(description="unsupported_claim | missing_objective | duplication | coverage_gap | leak")
    message: str = Field(min_length=5)
    section_or_item: Optional[str] = None
    source_chunk_ids: List[str] = Field(default_factory=list)


class ReviewResultContract(BaseModel):
    """Typed contract for Reviewer node outcomes stored in `review_results`."""

    model_config = ConfigDict(from_attributes=True)

    id: Optional[str] = None
    course_id: str
    lesson_id: Optional[str] = None
    lesson_version_id: Optional[str] = None
    target_type: str = Field(description="OUTLINE | LESSON | ASSESSMENT | EXTRACTION")
    revision_round: int = Field(default=0, ge=0)
    decision: ReviewDecision
    passed: bool
    findings_json: List[ReviewFindingContract] = Field(default_factory=list)
    coverage_metrics_json: Dict[str, Any] = Field(default_factory=dict)
    reviewer_model: Optional[str] = None
    ai_run_id: Optional[str] = None


class ProcessingJobContract(BaseModel):
    """Typed contract for resumable background job coordination."""

    model_config = ConfigDict(from_attributes=True)

    id: Optional[str] = None
    course_id: str
    user_id: str
    lesson_id: Optional[str] = None
    job_type: str
    status: JobStatus = JobStatus.QUEUED
    idempotency_key: Optional[str] = None
    checkpoint_thread_id: Optional[str] = None
    total_units: int = Field(default=0, ge=0)
    completed_units: int = Field(default=0, ge=0)
    current_stage: Optional[str] = None
    cancel_requested: bool = False
    retry_count: int = Field(default=0, ge=0)
    max_retries: int = Field(default=2, ge=0)
    payload_json: Dict[str, Any] = Field(default_factory=dict)
    result_summary_json: Dict[str, Any] = Field(default_factory=dict)
    error_message: Optional[str] = None


class AIRunContract(BaseModel):
    """Typed contract correlating LangChain calls, LangGraph nodes, tools, and jobs."""

    model_config = ConfigDict(from_attributes=True)

    id: Optional[str] = None
    course_id: str
    user_id: Optional[str] = None
    job_id: Optional[str] = None
    checkpoint_ref_id: Optional[str] = None
    lesson_version_id: Optional[str] = None
    agent_role: str
    node_name: Optional[str] = None
    provider: str
    model: str
    prompt_version: Optional[str] = None
    inference_policy: str = "cloud_with_local_fallback"
    fallback_used: bool = False
    fallback_reason: Optional[str] = None
    tool_calls_json: List[Dict[str, Any]] = Field(default_factory=list)
    usage_json: Dict[str, Any] = Field(default_factory=dict)
    duration_ms: int = Field(default=0, ge=0)
    status: str = "SUCCEEDED"
    error_message: Optional[str] = None


class AssetVersionLinkContract(BaseModel):
    """Typed link tying lesson videos/assessments to specific lesson & source versions."""

    model_config = ConfigDict(from_attributes=True)

    id: Optional[str] = None
    course_id: str
    lesson_id: str
    asset_type: str = Field(description="VIDEO | QUIZ | EXERCISE")
    video_asset_id: Optional[str] = None
    quiz_id: Optional[str] = None
    lesson_version_id: Optional[str] = None
    source_version: int = Field(default=1, ge=1)
    job_id: Optional[str] = None
    status: AssetLinkStatus = AssetLinkStatus.COMPLETED
    is_stale: bool = False
    stale_reason: Optional[str] = None


class GraphCheckpointContract(BaseModel):
    """Authorized thread identity and storage contract for LangGraph SqliteSaver."""

    model_config = ConfigDict(from_attributes=True)

    id: Optional[str] = None
    thread_id: str
    checkpoint_ns: str = ""
    last_checkpoint_id: Optional[str] = None
    user_id: str
    course_id: str
    job_id: Optional[str] = None
    lesson_version_id: Optional[str] = None
    graph_name: str
    status: str = "ACTIVE"
    interrupt_payload_json: Optional[Dict[str, Any]] = None
    checkpoint_backend: str = "sqlite_saver"
    checkpoint_db_path: Optional[str] = None


# ---------------------------------------------------------------------------
# LangGraph Authorized Thread Identity & Durable SqliteSaver Storage Helpers
# ---------------------------------------------------------------------------

def build_authorized_thread_id(
    user_id: str | UUID,
    course_id: str | UUID,
    graph_name: str,
    execution_id: str | UUID,
) -> str:
    """
    Build a deterministic, tenant-scoped LangGraph thread identifier carrying
    the owning `(user_id, course_id, graph_name, execution_id)` tuple.
    """
    uid = str(user_id).strip()
    cid = str(course_id).strip()
    gname = graph_name.strip().replace(":", "_")
    eid = str(execution_id).strip()
    if not uid or not cid or not gname or not eid:
        raise ValueError("user_id, course_id, graph_name, and execution_id must be non-empty.")
    return f"u:{uid}:c:{cid}:g:{gname}:e:{eid}"


def parse_authorized_thread_id(thread_id: str) -> Tuple[str, str, str, str]:
    """Parse and validate `(user_id, course_id, graph_name, execution_id)` from `thread_id`."""
    parts = thread_id.split(":")
    if (
        len(parts) != 8
        or parts[0] != "u"
        or parts[2] != "c"
        or parts[4] != "g"
        or parts[6] != "e"
        or not all(parts[idx] for idx in (1, 3, 5, 7))
    ):
        raise ValueError(f"Malformed authorized LangGraph thread_id: '{thread_id}'")
    return parts[1], parts[3], parts[5], parts[7]


def assert_thread_ownership(thread_id: str, user_id: str | UUID, course_id: str | UUID) -> None:
    """Verify `thread_id` strictly belongs to `(user_id, course_id)`."""
    owner_uid, owner_cid, _, _ = parse_authorized_thread_id(thread_id)
    if owner_uid != str(user_id) or owner_cid != str(course_id):
        raise PermissionError("Unauthorized LangGraph checkpoint thread access.")


def resolve_checkpoint_db_path(database_url: str) -> Path:
    """
    Derive the dedicated LangGraph checkpoint SQLite file next to the main SQLite DB
    to avoid write lock contention while keeping durable state co-located.
    """
    if database_url.startswith("sqlite:///"):
        raw_path = database_url[len("sqlite:///") :]
        if raw_path == ":memory:":
            return Path(":memory:")
        db_file = Path(raw_path).resolve()
        return db_file.with_name(f"{db_file.stem}_checkpoints{db_file.suffix or '.db'}")
    return Path("./Database/eduvance_checkpoints.db").resolve()


@contextmanager
def open_langgraph_sqlite_saver(checkpoint_db_path: Path | str) -> Iterator[SqliteSaver]:
    """
    Open and initialize a durable LangGraph `SqliteSaver` checkpointer backed by SQLite
    and close its dedicated connection deterministically on exit.
    """
    path_str = str(checkpoint_db_path)
    if path_str != ":memory:":
        Path(path_str).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path_str, check_same_thread=False)
    try:
        saver = SqliteSaver(conn)
        saver.setup()
        yield saver
    finally:
        conn.close()


def create_sqlite_backup(source_db_path: Path, backup_dir: Optional[Path] = None) -> Path:
    """Snapshot committed SQLite data, including WAL frames, without overwriting backups."""
    if not source_db_path.is_file():
        raise FileNotFoundError(f"Source database not found: {source_db_path}")
    target_dir = backup_dir or source_db_path.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    descriptor, filename = mkstemp(
        prefix=f"{source_db_path.stem}_backup_{stamp}_",
        suffix=source_db_path.suffix, dir=target_dir,
    )
    os.close(descriptor)
    backup_path = Path(filename)
    try:
        # A raw file copy misses committed transactions still in the WAL.
        # Read-only URI mode also prevents accidentally creating a missing source.
        source = sqlite3.connect(source_db_path.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            destination = sqlite3.connect(backup_path)
            try:
                source.backup(destination)
                if destination.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                    raise ValueError("SQLite backup integrity check failed")
            finally:
                destination.close()
        finally:
            source.close()
    except BaseException:
        backup_path.unlink(missing_ok=True)
        raise
    return backup_path
