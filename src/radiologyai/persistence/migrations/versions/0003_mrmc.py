"""Sessões de leitura MRMC."""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "mrmc_assignments",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("reader_id", sa.String(36), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("condition_id", sa.String(120), nullable=False),
        sa.Column("model_id", sa.String(120), nullable=False),
        sa.Column("arm", sa.String(16), nullable=False),
        sa.Column("seed", sa.Integer(), nullable=False),
        sa.Column("confidence_max", sa.Integer(), nullable=False),
        sa.Column("frozen", sa.JSON(), nullable=False),
    )
    op.create_index("ix_mrmc_assignments_reader_id", "mrmc_assignments", ["reader_id"])
    op.create_table(
        "mrmc_cases",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column(
            "assignment_id", sa.String(36), sa.ForeignKey("mrmc_assignments.id"), nullable=False
        ),
        sa.Column("series_id", sa.String(36), sa.ForeignKey("series.id"), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("frozen_finding", sa.JSON(), nullable=False),
        sa.Column("first_view_at", sa.DateTime(timezone=True)),
        sa.Column("aided_view_at", sa.DateTime(timezone=True)),
        sa.Column("unaided", sa.JSON(none_as_null=True)),
        sa.Column("aided", sa.JSON(none_as_null=True)),
        sa.Column("finished", sa.Boolean(), nullable=False),
        sa.UniqueConstraint("assignment_id", "position", name="uq_mrmc_cases_position"),
        sa.UniqueConstraint("assignment_id", "series_id", name="uq_mrmc_cases_series"),
    )


def downgrade() -> None:
    op.drop_table("mrmc_cases")
    op.drop_index("ix_mrmc_assignments_reader_id", table_name="mrmc_assignments")
    op.drop_table("mrmc_assignments")
