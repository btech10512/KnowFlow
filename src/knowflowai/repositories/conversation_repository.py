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
        """Retrieve a conversation using its ID."""
        statement = select(Conversation).where(Conversation.id == conversation_id)
        result = await self.session.execute(statement)
        return result.scalar_one_or_none()

    async def get_by_user_id(
        self,
        user_id: uuid.UUID
    ) -> list[Conversation]:
        """Retrieve all conversations belonging to a user."""
        statement = select(Conversation).where(Conversation.user_id == user_id)
        result = await self.session.execute(statement)
        return list(result.scalars().all())

    async def get_all(self) -> list[Conversation]:
        """Retrieve all conversations."""
        statement = select(Conversation)
        result = await self.session.execute(statement)
        return list(result.scalars().all())

    async def create(
        self,
        conversation: Conversation
    ) -> Conversation:
        """Create and persist a new conversation."""
        self.session.add(conversation)
        await self.session.commit()
        await self.session.refresh(conversation)
        return conversation

    async def update(
        self,
        conversation: Conversation
    ) -> Conversation | None:
        """Update an existing conversation."""
        existing_conversation = await self.get_by_id(conversation.id)
        if not existing_conversation:
            return None

        # conversation_data = conversation.model_dump()
        # for key, value in conversation_data.items():
        #     if hasattr(existing_conversation, key):
        #         setattr(existing_conversation, key, value)
        existing_conversation.title = conversation.title

        # self.session.add(existing_conversation)
        await self.session.commit()
        await self.session.refresh(existing_conversation)
        return existing_conversation

    async def delete(
        self,
        conversation_id: uuid.UUID
    ) -> bool:
        """Delete a conversation using its ID."""
        existing_conversation = await self.get_by_id(conversation_id)
        if not existing_conversation:
            return False

        await self.session.delete(existing_conversation)
        await self.session.commit()
        return True
