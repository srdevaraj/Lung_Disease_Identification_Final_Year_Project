"""add model_scores json column to predictions table

Revision ID: a3f1c8d92e04
Revises: 9c47cfed57fd
Create Date: 2026-12-13 20:25:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'a3f1c8d92e04'
down_revision: Union[str, Sequence[str], None] = '9c47cfed57fd'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column('predictions', sa.Column('model_scores', sa.JSON(), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column('predictions', 'model_scores')
