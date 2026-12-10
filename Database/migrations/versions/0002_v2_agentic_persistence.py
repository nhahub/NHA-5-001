"""Add V2 persistence tables for page provenance, lesson versions, jobs, checkpoints, AI runs, reviews, and asset links.

Revision ID: 0002
Revises: 0001
"""
from alembic import op
import sqlalchemy as sa


revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade():
    # Frozen migration schema snapshot; do not import live ORM models here.
    op.create_table(
        "document_pages",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("document_id", sa.String(length=36), nullable=False),
        sa.Column("source_version", sa.Integer(), nullable=False),
        sa.Column("page_number", sa.Integer(), nullable=False),
        sa.Column("extraction_method", sa.String(length=30), nullable=False),
        sa.Column("page_classification", sa.String(length=30), nullable=False),
        sa.Column("engine_name", sa.String(length=60), nullable=True),
        sa.Column("engine_version", sa.String(length=60), nullable=True),
        sa.Column("extracted_text", sa.Text(), nullable=False),
        sa.Column("corrected_text", sa.Text(), nullable=True),
        sa.Column("char_count", sa.Integer(), nullable=False),
        sa.Column("word_count", sa.Integer(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=True),
        sa.Column("needs_review", sa.Boolean(), nullable=False),
        sa.Column("bounding_boxes_json", sa.JSON(), nullable=True),
        sa.Column("quality_flags_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("document_id", "source_version", "page_number", name="uq_doc_page_version"),
    )
    op.create_index(op.f("ix_document_pages_document_id"), "document_pages", ["document_id"], unique=False)

    op.create_table(
        "lesson_versions",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("lesson_id", sa.String(length=36), nullable=False),
        sa.Column("version_number", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=30), nullable=False),
        sa.Column("title", sa.String(length=255), nullable=False),
        sa.Column("prerequisites_json", sa.JSON(), nullable=False),
        sa.Column("estimated_minutes", sa.Integer(), nullable=False),
        sa.Column("objectives_json", sa.JSON(), nullable=False),
        sa.Column("content_markdown", sa.Text(), nullable=False),
        sa.Column("structured_sections_json", sa.JSON(), nullable=False),
        sa.Column("source_refs_json", sa.JSON(), nullable=False),
        sa.Column("model_provider", sa.String(length=60), nullable=True),
        sa.Column("model_name", sa.String(length=120), nullable=True),
        sa.Column("prompt_version", sa.String(length=60), nullable=True),
        sa.Column("fallback_used", sa.Boolean(), nullable=False),
        sa.Column("fallback_reason", sa.Text(), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["lesson_id"], ["lessons.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("lesson_id", "version_number", name="uq_lesson_version_number"),
    )
    op.create_index(op.f("ix_lesson_versions_lesson_id"), "lesson_versions", ["lesson_id"], unique=False)

    op.create_table(
        "processing_jobs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("course_id", sa.String(length=36), nullable=False),
        sa.Column("user_id", sa.String(length=36), nullable=False),
        sa.Column("lesson_id", sa.String(length=36), nullable=True),
        sa.Column("job_type", sa.String(length=40), nullable=False),
        sa.Column("status", sa.String(length=30), nullable=False),
        sa.Column("idempotency_key", sa.String(length=128), nullable=True),
        sa.Column("checkpoint_thread_id", sa.String(length=128), nullable=True),
        sa.Column("total_units", sa.Integer(), nullable=False),
        sa.Column("completed_units", sa.Integer(), nullable=False),
        sa.Column("current_stage", sa.String(length=80), nullable=True),
        sa.Column("cancel_requested", sa.Boolean(), nullable=False),
        sa.Column("retry_count", sa.Integer(), nullable=False),
        sa.Column("max_retries", sa.Integer(), nullable=False),
        sa.Column("payload_json", sa.JSON(), nullable=False),
        sa.Column("result_summary_json", sa.JSON(), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["course_id"], ["courses.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["lesson_id"], ["lessons.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_processing_jobs_checkpoint_thread_id"), "processing_jobs", ["checkpoint_thread_id"], unique=False)
    op.create_index(op.f("ix_processing_jobs_course_id"), "processing_jobs", ["course_id"], unique=False)
    op.create_index(op.f("ix_processing_jobs_idempotency_key"), "processing_jobs", ["idempotency_key"], unique=False)
    op.create_index(op.f("ix_processing_jobs_lesson_id"), "processing_jobs", ["lesson_id"], unique=False)
    op.create_index(op.f("ix_processing_jobs_user_id"), "processing_jobs", ["user_id"], unique=False)

    op.create_table(
        "graph_checkpoints",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("thread_id", sa.String(length=128), nullable=False),
        sa.Column("checkpoint_ns", sa.String(length=128), nullable=False),
        sa.Column("last_checkpoint_id", sa.String(length=128), nullable=True),
        sa.Column("user_id", sa.String(length=36), nullable=False),
        sa.Column("course_id", sa.String(length=36), nullable=False),
        sa.Column("job_id", sa.String(length=36), nullable=True),
        sa.Column("lesson_version_id", sa.String(length=36), nullable=True),
        sa.Column("graph_name", sa.String(length=60), nullable=False),
        sa.Column("status", sa.String(length=30), nullable=False),
        sa.Column("interrupt_payload_json", sa.JSON(), nullable=True),
        sa.Column("checkpoint_backend", sa.String(length=60), nullable=False),
        sa.Column("checkpoint_db_path", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["course_id"], ["courses.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["job_id"], ["processing_jobs.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["lesson_version_id"], ["lesson_versions.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_graph_checkpoints_course_id"), "graph_checkpoints", ["course_id"], unique=False)
    op.create_index(op.f("ix_graph_checkpoints_job_id"), "graph_checkpoints", ["job_id"], unique=False)
    op.create_index(op.f("ix_graph_checkpoints_thread_id"), "graph_checkpoints", ["thread_id"], unique=True)
    op.create_index(op.f("ix_graph_checkpoints_user_id"), "graph_checkpoints", ["user_id"], unique=False)

    op.create_table(
        "ai_runs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("course_id", sa.String(length=36), nullable=False),
        sa.Column("user_id", sa.String(length=36), nullable=True),
        sa.Column("job_id", sa.String(length=36), nullable=True),
        sa.Column("checkpoint_ref_id", sa.String(length=36), nullable=True),
        sa.Column("lesson_version_id", sa.String(length=36), nullable=True),
        sa.Column("agent_role", sa.String(length=50), nullable=False),
        sa.Column("node_name", sa.String(length=80), nullable=True),
        sa.Column("provider", sa.String(length=40), nullable=False),
        sa.Column("model", sa.String(length=120), nullable=False),
        sa.Column("prompt_version", sa.String(length=60), nullable=True),
        sa.Column("inference_policy", sa.String(length=40), nullable=False),
        sa.Column("fallback_used", sa.Boolean(), nullable=False),
        sa.Column("fallback_reason", sa.Text(), nullable=True),
        sa.Column("tool_calls_json", sa.JSON(), nullable=False),
        sa.Column("usage_json", sa.JSON(), nullable=False),
        sa.Column("duration_ms", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=30), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["checkpoint_ref_id"], ["graph_checkpoints.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["course_id"], ["courses.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["job_id"], ["processing_jobs.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["lesson_version_id"], ["lesson_versions.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_ai_runs_course_id"), "ai_runs", ["course_id"], unique=False)
    op.create_index(op.f("ix_ai_runs_job_id"), "ai_runs", ["job_id"], unique=False)
    op.create_index(op.f("ix_ai_runs_user_id"), "ai_runs", ["user_id"], unique=False)

    op.create_table(
        "review_results",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("course_id", sa.String(length=36), nullable=False),
        sa.Column("lesson_id", sa.String(length=36), nullable=True),
        sa.Column("lesson_version_id", sa.String(length=36), nullable=True),
        sa.Column("target_type", sa.String(length=30), nullable=False),
        sa.Column("revision_round", sa.Integer(), nullable=False),
        sa.Column("decision", sa.String(length=30), nullable=False),
        sa.Column("passed", sa.Boolean(), nullable=False),
        sa.Column("findings_json", sa.JSON(), nullable=False),
        sa.Column("coverage_metrics_json", sa.JSON(), nullable=False),
        sa.Column("reviewer_model", sa.String(length=120), nullable=True),
        sa.Column("ai_run_id", sa.String(length=36), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["ai_run_id"], ["ai_runs.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["course_id"], ["courses.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["lesson_id"], ["lessons.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["lesson_version_id"], ["lesson_versions.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_review_results_course_id"), "review_results", ["course_id"], unique=False)
    op.create_index(op.f("ix_review_results_lesson_id"), "review_results", ["lesson_id"], unique=False)
    op.create_index(op.f("ix_review_results_lesson_version_id"), "review_results", ["lesson_version_id"], unique=False)

    op.create_table(
        "asset_version_links",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("course_id", sa.String(length=36), nullable=False),
        sa.Column("lesson_id", sa.String(length=36), nullable=False),
        sa.Column("asset_type", sa.String(length=30), nullable=False),
        sa.Column("video_asset_id", sa.String(length=36), nullable=True),
        sa.Column("quiz_id", sa.String(length=36), nullable=True),
        sa.Column("lesson_version_id", sa.String(length=36), nullable=True),
        sa.Column("source_version", sa.Integer(), nullable=False),
        sa.Column("job_id", sa.String(length=36), nullable=True),
        sa.Column("status", sa.String(length=30), nullable=False),
        sa.Column("is_stale", sa.Boolean(), nullable=False),
        sa.Column("stale_reason", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["course_id"], ["courses.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["job_id"], ["processing_jobs.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["lesson_id"], ["lessons.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["lesson_version_id"], ["lesson_versions.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["quiz_id"], ["quizzes.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["video_asset_id"], ["video_assets.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_asset_version_links_course_id"), "asset_version_links", ["course_id"], unique=False)
    op.create_index(op.f("ix_asset_version_links_lesson_id"), "asset_version_links", ["lesson_id"], unique=False)
    op.create_index(op.f("ix_asset_version_links_lesson_version_id"), "asset_version_links", ["lesson_version_id"], unique=False)
    op.create_index(op.f("ix_asset_version_links_quiz_id"), "asset_version_links", ["quiz_id"], unique=False)
    op.create_index(op.f("ix_asset_version_links_video_asset_id"), "asset_version_links", ["video_asset_id"], unique=False)


def downgrade():
    op.drop_index(op.f("ix_asset_version_links_video_asset_id"), table_name="asset_version_links")
    op.drop_index(op.f("ix_asset_version_links_quiz_id"), table_name="asset_version_links")
    op.drop_index(op.f("ix_asset_version_links_lesson_version_id"), table_name="asset_version_links")
    op.drop_index(op.f("ix_asset_version_links_lesson_id"), table_name="asset_version_links")
    op.drop_index(op.f("ix_asset_version_links_course_id"), table_name="asset_version_links")
    op.drop_table("asset_version_links")

    op.drop_index(op.f("ix_review_results_lesson_version_id"), table_name="review_results")
    op.drop_index(op.f("ix_review_results_lesson_id"), table_name="review_results")
    op.drop_index(op.f("ix_review_results_course_id"), table_name="review_results")
    op.drop_table("review_results")

    op.drop_index(op.f("ix_ai_runs_user_id"), table_name="ai_runs")
    op.drop_index(op.f("ix_ai_runs_job_id"), table_name="ai_runs")
    op.drop_index(op.f("ix_ai_runs_course_id"), table_name="ai_runs")
    op.drop_table("ai_runs")

    op.drop_index(op.f("ix_graph_checkpoints_user_id"), table_name="graph_checkpoints")
    op.drop_index(op.f("ix_graph_checkpoints_thread_id"), table_name="graph_checkpoints")
    op.drop_index(op.f("ix_graph_checkpoints_job_id"), table_name="graph_checkpoints")
    op.drop_index(op.f("ix_graph_checkpoints_course_id"), table_name="graph_checkpoints")
    op.drop_table("graph_checkpoints")

    op.drop_index(op.f("ix_processing_jobs_user_id"), table_name="processing_jobs")
    op.drop_index(op.f("ix_processing_jobs_lesson_id"), table_name="processing_jobs")
    op.drop_index(op.f("ix_processing_jobs_idempotency_key"), table_name="processing_jobs")
    op.drop_index(op.f("ix_processing_jobs_course_id"), table_name="processing_jobs")
    op.drop_index(op.f("ix_processing_jobs_checkpoint_thread_id"), table_name="processing_jobs")
    op.drop_table("processing_jobs")

    op.drop_index(op.f("ix_lesson_versions_lesson_id"), table_name="lesson_versions")
    op.drop_table("lesson_versions")

    op.drop_index(op.f("ix_document_pages_document_id"), table_name="document_pages")
    op.drop_table("document_pages")
