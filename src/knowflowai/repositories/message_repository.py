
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
        statement = select(Message).where(
            Message.id == message_id
        )
        result = await self.session.execute(statement)
        return result.scalar_one_or_none()

    async def get_by_conversation_id(
    self,
    conversation_id: uuid.UUID,
    limit: int | None = None,
) -> list[Message]:
        statement = select(Message).where(
            Message.conversation_id == conversation_id
        )

        if limit is not None:
            statement = (
                statement
                .order_by(
                    Message.created_at.desc(),
                    Message.id.desc(),
                )
                .limit(limit)
            )

            result = await self.session.execute(statement)
            messages = list(result.scalars().all())

            return list(reversed(messages))

        statement = statement.order_by(
            Message.created_at.asc(),
            Message.id.asc(),
        )

        result = await self.session.execute(statement)
        return list(result.scalars().all())

    async def create(
        self,
        message: Message
    ) -> Message:
        self.session.add(message)
        await self.session.flush()
        await self.session.refresh(message)
        return message

    async def delete(
        self,
        message_id: uuid.UUID
    ) -> bool:
        existing = await self.get_by_id(message_id)

        if not existing:
            return False

        await self.session.delete(existing)
        await self.session.flush()

        return True

    async def get_all(self) -> list[Message]:
        statement = select(Message).order_by(
            Message.created_at.asc(),
            Message.id.asc(),
        )
        result = await self.session.execute(statement)
        return list(result.scalars().all())
