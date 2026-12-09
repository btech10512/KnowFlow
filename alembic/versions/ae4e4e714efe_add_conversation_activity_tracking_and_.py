"""add conversation activity tracking and indexes

Revision ID: ae4e4e714efe
Revises: e3c8dc388ca4
Create Date: 2026-12-09 13:35:30.786202

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
import sqlmodel

# revision identifiers, used by Alembic.
revision: str = 'ae4e4e714efe'
down_revision: Union[str, Sequence[str], None] = 'e3c8dc388ca4'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None



def upgrade() -> None:
    """Upgrade schema."""

    op.add_column(
        "conversation",
        sa.Column(
            "updated_at",
            sqlmodel.sql.sqltypes.UTCDateTime(),
            nullable=True
        )
    )

    # Preserve existing records by using their creation timestamp.
    op.execute(
        "UPDATE conversation SET updated_at = created_at"
    )

    # Make the column non-nullable after populating existing rows.
    with op.batch_alter_table("conversation") as batch_op:
        batch_op.alter_column(
            "updated_at",
            existing_type=sqlmodel.sql.sqltypes.UTCDateTime(),
            nullable=False
        )

    op.create_index(
        op.f("ix_conversation_user_id"),
        "conversation",
        ["user_id"],
        unique=False
    )

    op.create_index(
        op.f("ix_message_conversation_id"),
        "message",
        ["conversation_id"],
        unique=False
    )


def downgrade() -> None:
    """Downgrade schema."""

    op.drop_index(
        op.f("ix_message_conversation_id"),
        table_name="message"
    )

    op.drop_index(
        op.f("ix_conversation_user_id"),
        table_name="conversation"
    )

    op.drop_column("conversation", "updated_at")
