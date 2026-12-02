"""Sessões persistentes para estudo de leitores MRMC.

Revision ID: 0003
Revises: 0002
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table("mrmc_studies", sa.Column("id", sa.String(36), primary_key=True))
    op.create_table(
        "mrmc_sessions",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("study_id", sa.String(36), sa.ForeignKey("mrmc_studies.id"), nullable=False),
        sa.Column("reader_id", sa.String(36), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("reader_code", sa.String(36), nullable=False),
        sa.Column("period", sa.Integer(), nullable=False),
        sa.Column("design", sa.JSON(), nullable=False),
        sa.Column("cases", sa.JSON(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("revision", sa.Integer(), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint("study_id", "reader_id", "period"),
    )
    op.create_index("ix_mrmc_sessions_reader_id", "mrmc_sessions", ["reader_id"])


def downgrade() -> None:
    op.drop_table("mrmc_sessions")
    op.drop_table("mrmc_studies")
