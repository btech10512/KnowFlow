import uuid
import pytest
import pytest_asyncio
from sqlmodel import SQLModel, StaticPool
from knowflowai.models import User, Conversation, Message
from knowflowai.repositories.conversation_repository import ConversationRepository
from knowflowai.repositories.message_repository import MessageRepository
from knowflowai.repositories.user_repository import UserRepository
from datetime import datetime, timedelta, timezone
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession

@pytest_asyncio.fixture
async def session():
    # 1. Create an in-memory async SQLite engine
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args = {"check_same_thread": False},
        poolclass=StaticPool
    )   

    # 2. Create all SQLModel tables
    async with engine.begin() as connection:
        await connection.run_sync(SQLModel.metadata.create_all)

    # 3. Create an AsyncSession
    async with AsyncSession(engine, expire_on_commit=False) as session:
        yield session
    # 4. Yield the session

    # 5. Dispose of the engine
    await engine.dispose()

# Helper to create a valid parent User and Conversation for foreign-key constraints
async def create_test_conversation(
    session, email: str = "msg_user@example.com", title: str = "Test Chat"
) -> Conversation:
    user_repo = UserRepository(session)
    user = await user_repo.create(
        User(
            full_name="Message User",
            email=email,
            hashed_password="hashed_password",
        )
    )
    conv_repo = ConversationRepository(session)
    return await conv_repo.create(
        Conversation(
            user_id=user.id,
            title=title,
        )
    )


@pytest.mark.asyncio
async def test_create_message(session):
    """Test creating a new message."""
    conversation = await create_test_conversation(session)
    repo = MessageRepository(session)

    message = Message(
        conversation_id=conversation.id,
        sender="user",
        content="Hello, how does KnowFlowAI work?",
    )

    created = await repo.create(message)

    assert created.id is not None
    assert isinstance(created.id, uuid.UUID)
    assert created.conversation_id == conversation.id
    assert created.sender == "user"
    assert created.content == "Hello, how does KnowFlowAI work?"
    assert created.created_at is not None

    persisted = await repo.get_by_id(created.id)
    assert persisted is not None
    assert persisted.content == "Hello, how does KnowFlowAI work?"


@pytest.mark.asyncio
async def test_get_message_by_id(session):
    """Test retrieving a message by ID."""
    conversation = await create_test_conversation(session)
    repo = MessageRepository(session)

    message = Message(
        conversation_id=conversation.id,
        sender="assistant",
        content="KnowFlowAI lets you chat with your documents.",
    )
    saved = await repo.create(message)

    retrieved = await repo.get_by_id(saved.id)

    assert retrieved is not None
    assert retrieved.id == saved.id
    assert retrieved.sender == "assistant"
    assert retrieved.content == "KnowFlowAI lets you chat with your documents."


@pytest.mark.asyncio
async def test_get_messages_by_conversation_id(session):
    """Test retrieving messages belonging to a conversation."""
    conv1 = await create_test_conversation(session, email="u1@example.com", title="Chat 1")
    conv2 = await create_test_conversation(session, email="u2@example.com", title="Chat 2")
    repo = MessageRepository(session)

    msg1 = await repo.create(
        Message(conversation_id=conv1.id, sender="user", content="First question")
    )
    msg2 = await repo.create(
        Message(conversation_id=conv1.id, sender="assistant", content="First answer")
    )
    await repo.create(
        Message(conversation_id=conv2.id, sender="user", content="Unrelated message")
    )

    conv1_messages = await repo.get_by_conversation_id(conv1.id)

    assert len(conv1_messages) == 2
    assert {m.id for m in conv1_messages} == {msg1.id, msg2.id}


@pytest.mark.asyncio
async def test_get_all_messages(session):
    """Test retrieving all messages."""
    conversation = await create_test_conversation(session)
    repo = MessageRepository(session)

    msg1 = await repo.create(
        Message(conversation_id=conversation.id, sender="user", content="Msg 1")
    )
    msg2 = await repo.create(
        Message(conversation_id=conversation.id, sender="assistant", content="Msg 2")
    )
    msg3 = await repo.create(
        Message(conversation_id=conversation.id, sender="user", content="Msg 3")
    )

    all_messages = await repo.get_all()

    assert len(all_messages) == 3
    assert {m.id for m in all_messages} == {msg1.id, msg2.id, msg3.id}


@pytest.mark.asyncio
async def test_delete_message(session):
    """Test deleting a message."""
    conversation = await create_test_conversation(session)
    repo = MessageRepository(session)

    message = Message(
        conversation_id=conversation.id,
        sender="user",
        content="Delete this message",
    )
    saved = await repo.create(message)

    result = await repo.delete(saved.id)
    assert result is True

    deleted = await repo.get_by_id(saved.id)
    assert deleted is None


@pytest.mark.asyncio
async def test_get_nonexistent_message(session):
    """Test retrieving a message that does not exist."""
    repo = MessageRepository(session)

    retrieved = await repo.get_by_id(uuid.uuid4())

    assert retrieved is None


@pytest.mark.asyncio
async def test_delete_nonexistent_message(session):
    """Test deleting a message that does not exist."""
    repo = MessageRepository(session)

    result = await repo.delete(uuid.uuid4())

    assert result is False


@pytest.mark.asyncio
async def test_create_does_not_commit_transaction(session):
    conversation = await create_test_conversation(session)
    repo = MessageRepository(session)

    message = await repo.create(
        Message(
            conversation_id=conversation.id,
            sender="user",
            content="Temporary message",
        )
    )

    message_id = message.id

    await session.rollback()

    result = await repo.get_by_id(message_id)

    assert result is None

@pytest.mark.asyncio
async def test_get_latest_messages_with_limit(session):
    conversation = await create_test_conversation(session)
    repo = MessageRepository(session)

    messages = []
    base_time = datetime.now(timezone.utc)
    for i in range(6):
        message = await repo.create(
            Message(
                conversation_id=conversation.id,
                sender="user" if i % 2 == 0 else "assistant",
                content=f"Message {i + 1}",
                created_at=base_time + timedelta(seconds=i),
            )
        )
        messages.append(message)

    latest_messages = await repo.get_by_conversation_id(
        conversation_id=conversation.id,
        limit=4,
    )

    assert len(latest_messages) == 4
    assert [message.content for message in latest_messages] == [
        "Message 3",
        "Message 4",
        "Message 5",
        "Message 6",
    ]