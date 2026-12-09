"""add user_id to signals and analyses

Revision ID: 0002_add_user_id
Revises: 0001_initial_schema
Create Date: 2026-12-09 23:10:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0002_add_user_id"
down_revision: str | Sequence[str] | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("signals", sa.Column("user_id", sa.Text(), nullable=True))
    op.create_index("ix_signals_user_id", "signals", ["user_id"], unique=False)
    op.add_column("analyses", sa.Column("user_id", sa.Text(), nullable=True))
    op.create_index("ix_analyses_user_id", "analyses", ["user_id"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_analyses_user_id", table_name="analyses")
    op.drop_column("analyses", "user_id")
    op.drop_index("ix_signals_user_id", table_name="signals")
    op.drop_column("signals", "user_id")
