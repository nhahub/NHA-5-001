"""Exercise migrations without touching the configured application database."""

from io import StringIO
from pathlib import Path
import sqlite3
from typing import TypedDict

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from langgraph.graph import END, START, StateGraph
from sqlalchemy import create_engine, func, inspect, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from Backend.core.persistence_contracts import (
    AIRunContract,
    AssetLinkStatus,
    AssetVersionLinkContract,
    GraphCheckpointContract,
    JobStatus,
    LessonVersionContract,
    LessonVersionStatus,
    PageClassification,
    PageProvenanceContract,
    ProcessingJobContract,
    ReviewDecision,
    ReviewResultContract,
    assert_thread_ownership,
    build_authorized_thread_id,
    create_sqlite_backup,
    open_langgraph_sqlite_saver,
    parse_authorized_thread_id,
    resolve_checkpoint_db_path,
)
from Database.models.all_models import (
    AIRun,
    AssetVersionLink,
    Base,
    Course,
    Document,
    DocumentPage,
    DocumentRevision,
    GraphCheckpointRef,
    Lesson,
    LessonProgress,
    LessonVersion,
    ProcessingJob,
    Quiz,
    ReviewResult,
    User,
    VideoAsset,
)


@pytest.fixture
def migrated_database():
    engine = create_engine("sqlite:///:memory:")
    with engine.connect() as connection:
        connection.exec_driver_sql("PRAGMA foreign_keys=ON")
        connection.commit()
        config = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
        config.attributes["connection"] = connection
        command.upgrade(config, "head")
        yield config, connection
    engine.dispose()


def test_schema_round_trip_and_repeated_upgrade(migrated_database):
    config, connection = migrated_database
    expected = set(Base.metadata.tables) | {"alembic_version"}
    assert set(inspect(connection).get_table_names()) == expected
    assert MigrationContext.configure(connection).get_current_revision() == "0005"
    assert compare_metadata(MigrationContext.configure(connection), Base.metadata) == []
    connection.execute(User.__table__.insert().values(
        id="user-a", email="test@example.invalid", password_hash="test-only",
        full_name="Migration Test"))
    connection.commit()
    command.upgrade(config, "head")
    assert connection.scalar(select(User.id)) == "user-a"
    connection.commit()
    command.downgrade(config, "base")
    assert set(inspect(connection).get_table_names()) == {"alembic_version"}
    assert MigrationContext.configure(connection).get_current_revision() is None
    connection.commit()
    command.upgrade(config, "head")
    assert compare_metadata(MigrationContext.configure(connection), Base.metadata) == []


def test_migrated_constraints_and_cascade(migrated_database):
    _, connection = migrated_database
    users, courses = User.__table__, Course.__table__
    connection.execute(users.insert().values(id="owner", email="owner@example.invalid",
                                             password_hash="test", full_name="Owner"))
    connection.commit()
    with pytest.raises(IntegrityError):
        connection.execute(users.insert().values(email="owner@example.invalid",
                                                 password_hash="test", full_name="Duplicate"))
    connection.rollback()
    with pytest.raises(IntegrityError):
        connection.execute(courses.insert().values(user_id="missing", title="Test", domain="Test"))
    connection.rollback()
    connection.execute(courses.insert().values(user_id="owner", title="Test", domain="Test"))
    connection.commit()
    connection.execute(users.delete().where(users.c.id == "owner"))
    connection.commit()
    assert connection.scalar(select(courses.c.id)) is None


def test_backup_includes_wal_and_never_overwrites(tmp_path):
    source = tmp_path / "live.db"
    with sqlite3.connect(source) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("CREATE TABLE records (value TEXT)")
        writer.execute("INSERT INTO records VALUES ('committed in WAL')")
        writer.commit()
        assert Path(str(source) + "-wal").stat().st_size > 0
        first = create_sqlite_backup(source, tmp_path / "backups")
        writer.execute("INSERT INTO records VALUES ('later commit')")
        writer.commit()
        second = create_sqlite_backup(source, tmp_path / "backups")
        assert first != second
        for backup, expected in ((first, 1), (second, 2)):
            connection = sqlite3.connect(backup)
            try:
                assert connection.execute("SELECT count(*) FROM records").fetchone() == (expected,)
                assert connection.execute("PRAGMA integrity_check").fetchone() == ("ok",)
            finally:
                connection.close()


def test_document_revision_upgrade_and_rollback_preserve_active_source(migrated_database):
    config, connection = migrated_database
    command.downgrade(config, "0002")
    connection.execute(User.__table__.insert().values(id="rev-owner", email="revision@example.invalid",
                        password_hash="test", full_name="Revision owner"))
    connection.execute(Course.__table__.insert().values(id="rev-course", user_id="rev-owner", title="Source", domain="General"))
    values = dict(id="rev-doc", course_id="rev-course", filename="active.pdf", file_path="active.pdf",
                  file_hash_sha256="a" * 64, page_count=1, file_size_bytes=100)
    connection.execute(Document.__table__.insert().values(**values))
    connection.commit()
    before = connection.execute(select(Document.__table__)).fetchall()
    connection.commit()
    command.upgrade(config, "head")
    connection.execute(DocumentRevision.__table__.insert().values(document_id="rev-doc", version_number=2,
        state="PENDING", filename="pending.pdf", file_path="pending.pdf", file_hash_sha256="b" * 64,
        page_count=2, file_size_bytes=200, affected_lesson_ids=[]))
    connection.commit()
    assert connection.execute(select(Document.__table__)).fetchall() == before
    connection.commit()
    command.downgrade(config, "0002")
    assert connection.execute(select(Document.__table__)).fetchall() == before
    connection.commit()
    command.upgrade(config, "head")
    assert compare_metadata(MigrationContext.configure(connection), Base.metadata) == []


def test_backup_failure_removes_partial_output(tmp_path):
    source = tmp_path / "corrupt.db"
    source.write_bytes(b"Not a SQLite database")
    destination = tmp_path / "backups"
    with pytest.raises(sqlite3.DatabaseError):
        create_sqlite_backup(source, destination)
    assert list(destination.iterdir()) == []
    with pytest.raises(FileNotFoundError):
        create_sqlite_backup(tmp_path / "missing.db", destination)


def test_offline_sql_generation():
    output = StringIO()
    config = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"),
                    output_buffer=output)
    command.upgrade(config, "head", sql=True)
    sql = output.getvalue()
    assert "CREATE TABLE users" in sql
    assert "CREATE TABLE workflow_tasks" in sql
    assert "CREATE TABLE document_pages" in sql
    assert "CREATE TABLE lesson_versions" in sql
    assert "CREATE TABLE graph_checkpoints" in sql
    assert "CREATE TABLE asset_version_links" in sql
    assert "0002" in sql


def test_disposable_copy_upgrade_and_rollback_preserves_existing_data(tmp_path):
    """Verify backup, upgrade to head, V2 writes, and rollback on a disposable DB copy."""
    real_db = Path(__file__).resolve().parents[2] / "Database" / "eduvance.db"
    if not real_db.exists():
        pytest.skip(f"Real DB fixture not found at {real_db}")

    disposable_db = create_sqlite_backup(real_db, tmp_path)
    backup_path = create_sqlite_backup(disposable_db, tmp_path / "backups")
    assert backup_path.exists()

    engine = create_engine(f"sqlite:///{disposable_db.as_posix()}", connect_args={"check_same_thread": False})
    try:
        with Session(engine) as session:
            before_counts = {
                "courses": session.scalar(select(func.count()).select_from(Course)),
                "lessons": session.scalar(select(func.count()).select_from(Lesson)),
                "videos": session.scalar(select(func.count()).select_from(VideoAsset)),
                "quizzes": session.scalar(select(func.count()).select_from(Quiz)),
                "progress": session.scalar(select(func.count()).select_from(LessonProgress)),
            }

        cfg = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
        with engine.connect() as conn:
            conn.exec_driver_sql("PRAGMA foreign_keys=ON")
            conn.commit()
            cfg.attributes["connection"] = conn
            command.upgrade(cfg, "head")
            conn.commit()
            assert MigrationContext.configure(conn).get_current_revision() == "0005"
            assert compare_metadata(MigrationContext.configure(conn), Base.metadata) == []

        with Session(engine) as session:
            assert session.scalar(select(func.count()).select_from(Course)) == before_counts["courses"]
            assert session.scalar(select(func.count()).select_from(Lesson)) == before_counts["lessons"]
            assert session.scalar(select(func.count()).select_from(VideoAsset)) == before_counts["videos"]
            assert session.scalar(select(func.count()).select_from(Quiz)) == before_counts["quizzes"]
            assert session.scalar(select(func.count()).select_from(LessonProgress)) == before_counts["progress"]

            sample_course = session.scalars(select(Course)).first()
            sample_doc = session.scalars(select(Document)).first()
            sample_lesson = session.scalars(select(Lesson)).first()
            assert sample_course and sample_doc and sample_lesson

            page = DocumentPage(
                document_id=sample_doc.id,
                source_version=1,
                page_number=1,
                extraction_method="NATIVE",
                page_classification=PageClassification.NATIVE.value,
                engine_name="pypdf",
                engine_version="6.19.0",
                extracted_text="Consensus protocols guarantee safety.",
                char_count=37,
                word_count=4,
                confidence=0.99,
            )
            lv = LessonVersion(
                lesson_id=sample_lesson.id,
                version_number=1,
                status=LessonVersionStatus.APPROVED.value,
                title=sample_lesson.title,
                objectives_json=["Explain consensus safety"],
                content_markdown="# Consensus Safety\nGrounded explanation.",
                model_provider="gemini",
                model_name="gemini-3.5-flash-lite",
                prompt_version="v2.0",
            )
            job = ProcessingJob(
                course_id=sample_course.id,
                user_id=sample_course.user_id,
                lesson_id=sample_lesson.id,
                job_type="LESSON_WRITING",
                status=JobStatus.COMPLETED.value,
                total_units=1,
                completed_units=1,
            )
            session.add_all([page, lv, job])
            session.flush()

            thread_id = build_authorized_thread_id(
                sample_course.user_id, sample_course.id, "lesson_writer", job.id
            )
            cp = GraphCheckpointRef(
                thread_id=thread_id,
                user_id=sample_course.user_id,
                course_id=sample_course.id,
                job_id=job.id,
                lesson_version_id=lv.id,
                graph_name="lesson_writer",
                status="COMPLETED",
                checkpoint_db_path=str(tmp_path / "checkpoints.db"),
            )
            session.add(cp)
            session.flush()

            run = AIRun(
                course_id=sample_course.id,
                user_id=sample_course.user_id,
                job_id=job.id,
                checkpoint_ref_id=cp.id,
                lesson_version_id=lv.id,
                agent_role="lesson_writer",
                provider="gemini",
                model="gemini-3.5-flash-lite",
                duration_ms=42,
                status="SUCCEEDED",
            )
            session.add(run)
            session.flush()

            rev = ReviewResult(
                course_id=sample_course.id,
                lesson_id=sample_lesson.id,
                lesson_version_id=lv.id,
                target_type="LESSON",
                revision_round=1,
                decision=ReviewDecision.APPROVED.value,
                passed=True,
                ai_run_id=run.id,
            )
            link = AssetVersionLink(
                course_id=sample_course.id,
                lesson_id=sample_lesson.id,
                asset_type="VIDEO",
                lesson_version_id=lv.id,
                job_id=job.id,
                status=AssetLinkStatus.COMPLETED.value,
            )
            session.add_all([rev, link])
            session.flush()

            assert PageProvenanceContract.model_validate(page).confidence == 0.99
            assert LessonVersionContract.model_validate(lv).version_number == 1
            assert ProcessingJobContract.model_validate(job).status == JobStatus.COMPLETED
            assert GraphCheckpointContract.model_validate(cp).thread_id == thread_id
            assert AIRunContract.model_validate(run).agent_role == "lesson_writer"
            assert ReviewResultContract.model_validate(rev).passed is True
            assert AssetVersionLinkContract.model_validate(link).status == AssetLinkStatus.COMPLETED
            session.commit()

        # Rollback head -> 0001 and verify original user data remains intact
        with engine.connect() as conn:
            conn.exec_driver_sql("PRAGMA foreign_keys=ON")
            conn.commit()
            cfg.attributes["connection"] = conn
            command.downgrade(cfg, "0001")
            conn.commit()
            assert MigrationContext.configure(conn).get_current_revision() == "0001"
            assert "document_pages" not in set(inspect(conn).get_table_names())

        with Session(engine) as session:
            assert session.scalar(select(func.count()).select_from(Course)) == before_counts["courses"]
            assert session.scalar(select(func.count()).select_from(Lesson)) == before_counts["lessons"]
            assert session.scalar(select(func.count()).select_from(VideoAsset)) == before_counts["videos"]

        # Re-upgrade cleanly 0001 -> head
        with engine.connect() as conn:
            cfg.attributes["connection"] = conn
            command.upgrade(cfg, "head")
            conn.commit()
            assert MigrationContext.configure(conn).get_current_revision() == "0005"
    finally:
        engine.dispose()


def test_langgraph_sqlite_saver_persistence_and_thread_ownership(tmp_path):
    """Verify LangGraph SqliteSaver durable state survives reopen and rejects unauthorized access."""
    thread_id = build_authorized_thread_id("u1", "c1", "course_workflow", "exec-42")
    assert parse_authorized_thread_id(thread_id) == ("u1", "c1", "course_workflow", "exec-42")
    assert_thread_ownership(thread_id, "u1", "c1")
    with pytest.raises(PermissionError):
        assert_thread_ownership(thread_id, "u2", "c1")

    cp_path = resolve_checkpoint_db_path(f"sqlite:///{(tmp_path / 'domain.db').as_posix()}")
    assert cp_path.name == "domain_checkpoints.db"

    class DemoState(TypedDict):
        step: int
        status: str

    builder = StateGraph(DemoState)
    builder.add_node("advance", lambda state: {"step": state["step"] + 1, "status": "saved"})
    builder.add_edge(START, "advance")
    builder.add_edge("advance", END)

    cfg = {"configurable": {"thread_id": thread_id}}
    with open_langgraph_sqlite_saver(cp_path) as saver:
        graph = builder.compile(checkpointer=saver)
        res = graph.invoke({"step": 1, "status": "init"}, config=cfg)
        assert res == {"step": 2, "status": "saved"}

    # Simulate process restart with fresh SqliteSaver connection
    with open_langgraph_sqlite_saver(cp_path) as reopened_saver:
        reopened_graph = builder.compile(checkpointer=reopened_saver)
        snapshot = reopened_graph.get_state(cfg)
        assert snapshot.values == {"step": 2, "status": "saved"}
