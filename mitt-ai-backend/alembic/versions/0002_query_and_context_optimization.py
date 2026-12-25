"""Add query optimization columns, conversation summaries, and composite indexes.

Revision ID: 0002_query_and_context_optimization
Revises: 0001_initial_schema
Create Date: 2026-12-25
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0002_query_context_opt"
down_revision = "0001_initial_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "conversation_messages",
        sa.Column("is_deleted", sa.Boolean(), nullable=False, server_default=sa.false()),
    )
    op.add_column(
        "conversation_messages",
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(
        "ix_conv_msg_user_session_active_created",
        "conversation_messages",
        ["user_id", "session_id", "is_deleted", "created_at"],
    )

    op.create_table(
        "conversation_summaries",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column(
            "session_id",
            sa.String(64),
            sa.ForeignKey("conversation_sessions.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "user_id",
            sa.String(64),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("summary_text", sa.Text(), nullable=False),
        sa.Column("covered_until", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index(
        "ix_conv_sum_user_session_created",
        "conversation_summaries",
        ["user_id", "session_id", "created_at"],
    )

    op.add_column(
        "memories",
        sa.Column("importance", sa.Integer(), nullable=False, server_default="1"),
    )
    op.add_column(
        "memories",
        sa.Column("project", sa.String(80), nullable=True),
    )
    op.add_column(
        "memories",
        sa.Column("is_confirmed", sa.Boolean(), nullable=False, server_default=sa.true()),
    )
    op.add_column(
        "memories",
        sa.Column("is_sensitive", sa.Boolean(), nullable=False, server_default=sa.false()),
    )
    op.add_column(
        "memories",
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(
        "ix_memories_user_active_confirmed_imp",
        "memories",
        ["user_id", "is_deleted", "is_confirmed", "importance", "updated_at"],
    )
    op.create_index(
        "ix_memories_user_project",
        "memories",
        ["user_id", "project", "is_deleted"],
    )

    op.create_index(
        "ix_tasks_user_status_project_due",
        "tasks",
        ["user_id", "status", "project", "due_date"],
    )
    op.create_index(
        "ix_tasks_user_status_priority_due",
        "tasks",
        ["user_id", "status", "priority", "due_date"],
    )
    op.create_index(
        "ix_tasks_user_cursor",
        "tasks",
        ["user_id", "created_at", "id"],
    )

    op.create_index(
        "ix_reminders_status_due_retry",
        "reminders",
        ["status", "remind_at_utc", "next_retry_at_utc"],
    )
    op.create_index(
        "ix_reminders_user_status_due_id",
        "reminders",
        ["user_id", "status", "remind_at_utc", "id"],
    )


def downgrade() -> None:
    op.drop_index("ix_reminders_user_status_due_id", table_name="reminders")
    op.drop_index("ix_reminders_status_due_retry", table_name="reminders")
    op.drop_index("ix_tasks_user_cursor", table_name="tasks")
    op.drop_index("ix_tasks_user_status_priority_due", table_name="tasks")
    op.drop_index("ix_tasks_user_status_project_due", table_name="tasks")
    op.drop_index("ix_memories_user_project", table_name="memories")
    op.drop_index("ix_memories_user_active_confirmed_imp", table_name="memories")
    op.drop_column("memories", "expires_at")
    op.drop_column("memories", "is_sensitive")
    op.drop_column("memories", "is_confirmed")
    op.drop_column("memories", "project")
    op.drop_column("memories", "importance")
    op.drop_index("ix_conv_sum_user_session_created", table_name="conversation_summaries")
    op.drop_table("conversation_summaries")
    op.drop_index("ix_conv_msg_user_session_active_created", table_name="conversation_messages")
    op.drop_column("conversation_messages", "expires_at")
    op.drop_column("conversation_messages", "is_deleted")
