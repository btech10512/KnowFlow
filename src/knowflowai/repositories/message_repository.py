import uuid

from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from knowflowai.models import Message


class MessageRepository:

    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_by_id(
        self,
        message_id: uuid.UUID
    ) -> Message | None:
        """Retrieve a message using its ID."""
        statement = select(Message).where(Message.id == message_id)
        result = await self.session.execute(statement)
        return result.scalar_one_or_none()

    async def get_by_conversation_id(
        self,
        conversation_id: uuid.UUID
    ) -> list[Message]:
        """Retrieve all messages belonging to a conversation."""
        statement = select(Message).where(Message.conversation_id == conversation_id).order_by(Message.created_at.asc())
        result = await self.session.execute(statement)
        return list(result.scalars().all())

    async def get_all(self) -> list[Message]:
        """Retrieve all messages."""
        statement = select(Message)
        result = await self.session.execute(statement)
        return list(result.scalars().all())

    async def create(
        self,
        message: Message
    ) -> Message:
        """Create and persist a new message."""
        self.session.add(message)
        await self.session.commit()
        await self.session.refresh(message)
        return message

    async def delete(
        self,
        message_id: uuid.UUID
    ) -> bool:
        """Delete a message using its ID."""
        existing_message = await self.get_by_id(message_id)
        if not existing_message:
            return False

        await self.session.delete(existing_message)
        await self.session.commit()
        return True
