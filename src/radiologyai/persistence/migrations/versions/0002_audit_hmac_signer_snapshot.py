"""auditoria com HMAC, instantâneo do signatário e senha de uso único

* ``audit_events.hash_scheme`` (REQ-196): eventos existentes ficam ``sha256-v1``
  (continuam verificando); eventos novos com chave de servidor são HMAC.
* ``reports.signer_name`` / ``signer_professional_id`` / ``signature_version``
  (REQ-197): identidade do signatário congelada na assinatura. Laudos assinados
  antes desta revisão ficam com ``signature_version`` nulo (= 1, mensagem antiga).
* ``users.must_change_password`` (REQ-200): senha definida por administrador é de
  uso único.

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-28
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("audit_events", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column(
                "hash_scheme",
                sa.String(length=16),
                server_default="sha256-v1",
                nullable=False,
            )
        )
    with op.batch_alter_table("reports", schema=None) as batch_op:
        batch_op.add_column(sa.Column("signer_name", sa.String(length=200), nullable=True))
        batch_op.add_column(
            sa.Column("signer_professional_id", sa.String(length=64), nullable=True)
        )
        batch_op.add_column(sa.Column("signature_version", sa.Integer(), nullable=True))
    with op.batch_alter_table("users", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column(
                "must_change_password",
                sa.Boolean(),
                server_default=sa.false(),
                nullable=False,
            )
        )


def downgrade() -> None:
    with op.batch_alter_table("users", schema=None) as batch_op:
        batch_op.drop_column("must_change_password")
    with op.batch_alter_table("reports", schema=None) as batch_op:
        batch_op.drop_column("signature_version")
        batch_op.drop_column("signer_professional_id")
        batch_op.drop_column("signer_name")
    with op.batch_alter_table("audit_events", schema=None) as batch_op:
        batch_op.drop_column("hash_scheme")
