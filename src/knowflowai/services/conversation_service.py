
import uuid

from datetime import datetime, timezone, timedelta

from sqlalchemy.ext.asyncio import AsyncSession

from knowflowai.models import Conversation, Message
from knowflowai.repositories.conversation_repository import ConversationRepository
from knowflowai.repositories.message_repository import MessageRepository
from knowflowai.exceptions.conversation_exceptions import ConversationNotFoundError


class ConversationService:

    def __init__(
        self,
        session: AsyncSession,
        conversation_repository: ConversationRepository,
        message_repository: MessageRepository,
    ):
        self.session = session
        self.conversation_repository = conversation_repository
        self.message_repository = message_repository

    async def create_conversation(
        self,
        user_id: uuid.UUID,
        title: str = "New conversation",
    ) -> Conversation:

        conversation = Conversation(
            user_id=user_id,
            title=title,
        )

        try:
            created = await self.conversation_repository.create(conversation)
            await self.session.commit()
            return created

        except Exception:
            await self.session.rollback()
            raise

    async def get_user_conversations(
        self,
        user_id: uuid.UUID,
    ) -> list[Conversation]:

        return await self.conversation_repository.get_by_user_id(user_id)

    async def get_conversation(
        self,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
    ) -> Conversation:

        conversation = await self.conversation_repository.get_by_user_id_and_id(
            user_id=user_id,
            conversation_id=conversation_id,
        )

        if not conversation:
            raise ConversationNotFoundError()

        return conversation

    async def rename_conversation(
        self,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
        title: str,
    ) -> Conversation:

        conversation = await self.get_conversation(
            user_id=user_id,
            conversation_id=conversation_id,
        )

        conversation.title = title
        conversation.updated_at = datetime.now(timezone.utc)

        try:
            await self.session.flush()
            await self.session.commit()
            await self.session.refresh(conversation)
            return conversation

        except Exception:
            await self.session.rollback()
            raise

    async def delete_conversation(
        self,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
    ) -> None:

        conversation = await self.get_conversation(
            user_id=user_id,
            conversation_id=conversation_id,
        )

        try:
            deleted = await self.conversation_repository.delete(
                conversation.id
            )

            if not deleted:
                raise ConversationNotFoundError()

            await self.session.commit()

        except Exception:
            await self.session.rollback()
            raise

    async def get_conversation_messages(
        self,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
        limit: int | None = None,
    ) -> list[Message]:

        await self.get_conversation(
            user_id=user_id,
            conversation_id=conversation_id,
        )

        return await self.message_repository.get_by_conversation_id(
            conversation_id,
            limit=limit
        )
    async def create_message_pair(
    self,
    user_id: uuid.UUID,
    conversation_id: uuid.UUID,
    user_content: str,
    assistant_content: str,
    ) -> tuple[Message, Message]:
            conversation = await self.get_conversation(
            user_id=user_id,
            conversation_id=conversation_id,
        )
            timestamp = datetime.now(timezone.utc)
            user_message = Message(
                conversation_id=conversation.id,
                sender="user",
                content=user_content,
                created_at=timestamp
            )

            assistant_message = Message(
                conversation_id=conversation.id,
                sender="assistant",
                content=assistant_content,
                created_at=timestamp + timedelta(microseconds=1)
            )

            conversation.updated_at = datetime.now(timezone.utc)

            try:
                await self.message_repository.create(user_message)
                await self.message_repository.create(assistant_message)

                await self.session.commit()

                await self.session.refresh(user_message)
                await self.session.refresh(assistant_message)

                return user_message, assistant_message

            except Exception:
                await self.session.rollback()
                raise
