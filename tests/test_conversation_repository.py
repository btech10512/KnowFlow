import uuid
import pytest
import pytest_asyncio
from knowflowai.models import User, Conversation
from knowflowai.repositories.conversation_repository import ConversationRepository
from knowflowai.repositories.user_repository import UserRepository

from sqlmodel import SQLModel, StaticPool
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

# Helper to create a valid parent user for foreign-key constraints
async def create_test_user(session, email: str = "chat_user@example.com") -> User:
    user_repo = UserRepository(session)
    user = User(
        full_name="Chat User",
        email=email,
        hashed_password="hashed_password",
    )
    return await user_repo.create(user)


@pytest.mark.asyncio
async def test_create_conversation(session):
    """Test creating a new conversation."""
    user = await create_test_user(session)
    repo = ConversationRepository(session)

    conversation = Conversation(
        user_id=user.id,
        title="New AI Chat",
    )

    created = await repo.create(conversation)

    assert created.id is not None
    assert isinstance(created.id, uuid.UUID)
    assert created.user_id == user.id
    assert created.title == "New AI Chat"

    persisted = await repo.get_by_id(created.id)
    assert persisted is not None
    assert persisted.title == "New AI Chat"


@pytest.mark.asyncio
async def test_get_conversation_by_id(session):
    """Test retrieving a conversation by ID."""
    user = await create_test_user(session)
    repo = ConversationRepository(session)

    conversation = Conversation(
        user_id=user.id,
        title="Architecture Discussion",
    )
    saved = await repo.create(conversation)

    retrieved = await repo.get_by_id(saved.id)

    assert retrieved is not None
    assert retrieved.id == saved.id
    assert retrieved.title == "Architecture Discussion"


@pytest.mark.asyncio
async def test_get_conversations_by_user_id(session):
    """Test retrieving all conversations belonging to a user."""
    user1 = await create_test_user(session, email="user1@example.com")
    user2 = await create_test_user(session, email="user2@example.com")
    repo = ConversationRepository(session)

    conv1 = await repo.create(Conversation(user_id=user1.id, title="User 1 Chat A"))
    conv2 = await repo.create(Conversation(user_id=user1.id, title="User 1 Chat B"))
    await repo.create(Conversation(user_id=user2.id, title="User 2 Chat"))

    user1_conversations = await repo.get_by_user_id(user1.id)

    assert len(user1_conversations) == 2
    assert {c.id for c in user1_conversations} == {conv1.id, conv2.id}


@pytest.mark.asyncio
async def test_get_all_conversations(session):
    """Test retrieving all conversations."""
    user = await create_test_user(session)
    repo = ConversationRepository(session)

    conv1 = await repo.create(Conversation(user_id=user.id, title="Chat 1"))
    conv2 = await repo.create(Conversation(user_id=user.id, title="Chat 2"))
    conv3 = await repo.create(Conversation(user_id=user.id, title="Chat 3"))

    all_conversations = await repo.get_all()

    assert len(all_conversations) == 3
    assert {c.id for c in all_conversations} == {conv1.id, conv2.id, conv3.id}


@pytest.mark.asyncio
async def test_update_conversation(session):
    """Test updating a conversation title."""
    user = await create_test_user(session)
    repo = ConversationRepository(session)

    conversation = Conversation(
        user_id=user.id,
        title="Untitled Conversation",
    )
    saved = await repo.create(conversation)

    saved.title = "Updated Conversation Title"
    updated = await repo.update(saved)

    assert updated is not None
    assert updated.id == saved.id
    assert updated.title == "Updated Conversation Title"

    retrieved = await repo.get_by_id(saved.id)
    assert retrieved is not None
    assert retrieved.title == "Updated Conversation Title"


@pytest.mark.asyncio
async def test_delete_conversation(session):
    """Test deleting a conversation."""
    user = await create_test_user(session)
    repo = ConversationRepository(session)

    conversation = Conversation(
        user_id=user.id,
        title="Temporary Chat",
    )
    saved = await repo.create(conversation)

    result = await repo.delete(saved.id)
    assert result is True

    deleted = await repo.get_by_id(saved.id)
    assert deleted is None


@pytest.mark.asyncio
async def test_get_nonexistent_conversation(session):
    """Test retrieving a conversation that does not exist."""
    repo = ConversationRepository(session)

    retrieved = await repo.get_by_id(uuid.uuid4())

    assert retrieved is None


@pytest.mark.asyncio
async def test_delete_nonexistent_conversation(session):
    """Test deleting a conversation that does not exist."""
    repo = ConversationRepository(session)

    result = await repo.delete(uuid.uuid4())

    assert result is False

@pytest.mark.asyncio
async def test_get_conversations_for_user_with_no_conversations(session):
    user = await create_test_user(session)
    repo = ConversationRepository(session)

    conversations = await repo.get_by_user_id(user.id)

    assert conversations == []

@pytest.mark.asyncio
async def test_get_conversation_rejects_another_users_access(session):
    user1 = await create_test_user(session, email="owner@example.com")
    user2 = await create_test_user(session, email="other@example.com")

    repo = ConversationRepository(session)

    conversation = await repo.create(
        Conversation(
            user_id=user1.id,
            title="Private conversation",
        )
    )

    result = await repo.get_by_user_id_and_id(
        user_id=user2.id,
        conversation_id=conversation.id,
    )

    assert result is None

@pytest.mark.asyncio
async def test_create_does_not_commit_transaction(session):
    user = await create_test_user(session)
    repo = ConversationRepository(session)

    conversation = await repo.create(
        Conversation(
            user_id=user.id,
            title="Temporary conversation",
        )
    )

    conversation_id = conversation.id

    await session.rollback()

    result = await repo.get_by_id(conversation_id)

    assert result is None