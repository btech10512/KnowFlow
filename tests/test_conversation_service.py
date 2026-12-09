
import uuid

import pytest
import pytest_asyncio

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlmodel import SQLModel, StaticPool

from knowflowai.models import User, Conversation, Message
from knowflowai.repositories.user_repository import UserRepository
from knowflowai.repositories.conversation_repository import ConversationRepository
from knowflowai.repositories.message_repository import MessageRepository
from knowflowai.services.conversation_service import ConversationService
from knowflowai.exceptions.conversation_exceptions import ConversationNotFoundError


@pytest_asyncio.fixture
async def session():
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    async with engine.begin() as connection:
        await connection.run_sync(SQLModel.metadata.create_all)

    async with AsyncSession(engine, expire_on_commit=False) as session:
        yield session

    await engine.dispose()


async def create_test_user(session, email="test@example.com"):
    repo = UserRepository(session)

    return await repo.create(
        User(
            full_name="Test User",
            email=email,
            hashed_password="hashed_password",
        )
    )


@pytest.fixture
def service(session):
    return ConversationService(
        session=session,
        conversation_repository=ConversationRepository(session),
        message_repository=MessageRepository(session),
    )


@pytest.mark.asyncio
async def test_create_conversation(session, service):
    user = await create_test_user(session)

    conversation = await service.create_conversation(user.id, "Test Chat")

    assert conversation.id is not None
    assert conversation.user_id == user.id
    assert conversation.title == "Test Chat"


@pytest.mark.asyncio
async def test_get_user_conversations(session, service):
    user = await create_test_user(session)

    await service.create_conversation(user.id, "Chat 1")
    await service.create_conversation(user.id, "Chat 2")

    conversations = await service.get_user_conversations(user.id)

    assert len(conversations) == 2


@pytest.mark.asyncio
async def test_get_conversation(session, service):
    user = await create_test_user(session)

    created = await service.create_conversation(user.id, "My Chat")

    conversation = await service.get_conversation(user.id, created.id)

    assert conversation.id == created.id


@pytest.mark.asyncio
async def test_get_conversation_rejects_another_user(session, service):
    owner = await create_test_user(session, "owner@example.com")
    another_user = await create_test_user(session, "another@example.com")

    created = await service.create_conversation(owner.id, "Private Chat")

    with pytest.raises(ConversationNotFoundError):
        await service.get_conversation(another_user.id, created.id)


@pytest.mark.asyncio
async def test_rename_conversation(session, service):
    user = await create_test_user(session)

    created = await service.create_conversation(user.id, "Old Title")

    updated = await service.rename_conversation(
        user.id,
        created.id,
        "New Title",
    )

    assert updated.title == "New Title"
    assert updated.updated_at >= created.created_at


@pytest.mark.asyncio
async def test_delete_conversation(session, service):
    user = await create_test_user(session)

    created = await service.create_conversation(user.id, "Temporary Chat")

    await service.delete_conversation(user.id, created.id)

    with pytest.raises(ConversationNotFoundError):
        await service.get_conversation(user.id, created.id)


@pytest.mark.asyncio
async def test_get_conversation_messages(session, service):
    user = await create_test_user(session)

    conversation = await service.create_conversation(user.id)

    message_repo = MessageRepository(session)

    await message_repo.create(
        Message(
            conversation_id=conversation.id,
            sender="user",
            content="Hello",
        )
    )

    await message_repo.create(
        Message(
            conversation_id=conversation.id,
            sender="assistant",
            content="Hello! How can I help?",
        )
    )

    messages = await service.get_conversation_messages(
        user.id,
        conversation.id,
    )

    assert len(messages) == 2
    assert messages[0].sender == "user"
    assert messages[1].sender == "assistant"

@pytest.mark.asyncio
async def test_create_conversation_rolls_back_on_failure(
    session,
    service,
    monkeypatch,
):
    user = await create_test_user(session)
    user_id = user.id

    await session.commit()

    async def failing_create(conversation):
        session.add(conversation)
        await session.flush()
        raise RuntimeError("Simulated database failure")

    monkeypatch.setattr(
        service.conversation_repository,
        "create",
        failing_create,
    )

    with pytest.raises(RuntimeError):
        await service.create_conversation(user_id, "Failed Chat")

    conversations = await service.get_user_conversations(user_id)

    assert conversations == []

@pytest.mark.asyncio
async def test_create_message_pair(session, service):
    user = await create_test_user(session)
    conversation = await service.create_conversation(user.id)

    user_message, assistant_message = await service.create_message_pair(
        user_id=user.id,
        conversation_id=conversation.id,
        user_content="What is RAG?",
        assistant_content="RAG stands for Retrieval-Augmented Generation.",
    )

    assert user_message.sender == "user"
    assert user_message.content == "What is RAG?"

    assert assistant_message.sender == "assistant"
    assert assistant_message.content == (
        "RAG stands for Retrieval-Augmented Generation."
    )

    messages = await service.get_conversation_messages(
        user.id,
        conversation.id,
    )

    assert len(messages) == 2

@pytest.mark.asyncio
async def test_create_message_pair_rejects_another_user(
    session,
    service,
):
    owner = await create_test_user(session, "owner@example.com")
    another_user = await create_test_user(session, "another@example.com")

    conversation = await service.create_conversation(owner.id)

    with pytest.raises(ConversationNotFoundError):
        await service.create_message_pair(
            user_id=another_user.id,
            conversation_id=conversation.id,
            user_content="Unauthorized question",
            assistant_content="Unauthorized answer",
        )

    messages = await service.message_repository.get_by_conversation_id(
        conversation.id
    )

    assert messages == []

@pytest.mark.asyncio
async def test_create_message_pair_rolls_back_on_failure(
    session,
    service,
    monkeypatch,
):
    user = await create_test_user(session)
    conversation = await service.create_conversation(user.id)

    conversation_id = conversation.id
    user_id = user.id

    original_create = service.message_repository.create
    call_count = 0

    async def failing_create(message):
        nonlocal call_count
        call_count += 1

        if call_count == 2:
            raise RuntimeError("Simulated database failure")

        return await original_create(message)

    monkeypatch.setattr(
        service.message_repository,
        "create",
        failing_create,
    )

    with pytest.raises(RuntimeError, match="Simulated database failure"):
        await service.create_message_pair(
            user_id=user_id,
            conversation_id=conversation_id,
            user_content="What is RAG?",
            assistant_content="RAG is Retrieval-Augmented Generation.",
        )

    messages = await service.message_repository.get_by_conversation_id(
        conversation_id
    )

    assert messages == []