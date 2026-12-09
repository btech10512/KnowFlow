
import uuid

from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from knowflowai.models import Conversation


class ConversationRepository:

    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_by_id(
        self,
        conversation_id: uuid.UUID
    ) -> Conversation | None:
        statement = select(Conversation).where(
            Conversation.id == conversation_id
        )
        result = await self.session.execute(statement)
        return result.scalar_one_or_none()

    async def get_by_user_id_and_id(
        self,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID
    ) -> Conversation | None:
        """Retrieve a conversation only if it belongs to the user."""
        statement = select(Conversation).where(
            Conversation.id == conversation_id,
            Conversation.user_id == user_id
        )
        result = await self.session.execute(statement)
        return result.scalar_one_or_none()

    async def get_by_user_id(
        self,
        user_id: uuid.UUID
    ) -> list[Conversation]:
        statement = (
            select(Conversation)
            .where(Conversation.user_id == user_id)
            .order_by(Conversation.updated_at.desc())
        )
        result = await self.session.execute(statement)
        return list(result.scalars().all())

    async def get_all(self) -> list[Conversation]:
        statement = select(Conversation)
        result = await self.session.execute(statement)
        return list(result.scalars().all())

    async def create(
        self,
        conversation: Conversation
    ) -> Conversation:
        self.session.add(conversation)
        await self.session.flush()
        await self.session.refresh(conversation)
        return conversation

    async def update(
        self,
        conversation: Conversation
    ) -> Conversation | None:
        existing = await self.get_by_id(conversation.id)

        if not existing:
            return None

        existing.title = conversation.title

        await self.session.flush()
        await self.session.refresh(existing)

        return existing

    async def delete(
        self,
        conversation_id: uuid.UUID
    ) -> bool:
        existing = await self.get_by_id(conversation_id)

        if not existing:
            return False

        await self.session.delete(existing)
        await self.session.flush()

        return True
