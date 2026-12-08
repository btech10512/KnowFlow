import pytest
import pytest_asyncio
import uuid


from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlmodel import SQLModel, StaticPool

from knowflowai.models import User
from knowflowai.repositories.user_repository import UserRepository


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


@pytest.mark.asyncio
async def test_get_by_email_not_found(session):
    # Initialize UserRepository
    repo = UserRepository(session)
    # Search for unknown@example.com
    user = await repo.get_by_email("unknown@example.com")
    # Assert that the result is None
    assert user is None


@pytest.mark.asyncio
async def test_get_by_email_found(session):
    repo = UserRepository(session)

    user = User(
        full_name="Test User",
        email="test@example.com",
        hashed_password="hashed_password"
    )

    # Save user using repository
    saved_user = await repo.create(user)
    # Retrieve user using email
    retrieved_user = await repo.get_by_email(saved_user.email)
    # Assert retrieved user matches original user
    assert retrieved_user is not None
    assert retrieved_user.id == saved_user.id
    assert retrieved_user.full_name == user.full_name
    assert retrieved_user.email == user.email
    assert retrieved_user.hashed_password == user.hashed_password

@pytest.mark.asyncio
async def test_get_by_id(session):
    repo = UserRepository(session)

    user = User(
        full_name="Test User",
        email="test@example.com",
        hashed_password="hashed_password",
    )

    saved_user = await repo.create(user)

    retrieved_user = await repo.get_by_id(saved_user.id)
    
    assert retrieved_user is not None
    assert retrieved_user.id == saved_user.id

@pytest.mark.asyncio
async def test_get_by_id_not_found(session):
    repo = UserRepository(session)

    # Generate a UUID using uuid.uuid4()
    random_id = uuid.uuid4()

    # Call repo.get_by_id() with that UUID
    retrieved_user = await repo.get_by_id(random_id)

    # Assert that the result is None
    assert retrieved_user is None

@pytest.mark.asyncio
async def test_get_all(session):
    repo = UserRepository(session)

    user1 = User(
        full_name="Alice Smith",
        email="alice@example.com",
        hashed_password="hashed_password_1",
    )
    user2 = User(
        full_name="Bob Jones",
        email="bob@example.com",
        hashed_password="hashed_password_2",
    )
    user3 = User(
        full_name="Charlie Brown",
        email="charlie@example.com",
        hashed_password="hashed_password_3",
    )

    saved_user1 = await repo.create(user1)
    saved_user2 = await repo.create(user2)
    saved_user3 = await repo.create(user3)

    users = await repo.get_all()

    assert len(users) == 3

    returned_emails = {u.email for u in users}
    assert returned_emails == {
        saved_user1.email,
        saved_user2.email,
        saved_user3.email,
    }


@pytest.mark.asyncio
async def test_create_user(session):
    repo = UserRepository(session)

    user = User(
        full_name="Test User",
        email="test@example.com",
        hashed_password="hashed_password",
    )

    # Create and save the user
    created_user = await repo.create(user)

    # Assert the returned user has a generated UUID and matching fields
    assert created_user.id is not None
    assert isinstance(created_user.id, uuid.UUID)
    assert created_user.full_name == "Test User"
    assert created_user.email == "test@example.com"
    assert created_user.hashed_password == "hashed_password"

    # Verify the record was actually persisted in the database
    persisted_user = await repo.get_by_id(created_user.id)
    assert persisted_user is not None
    assert persisted_user.email == "test@example.com"


@pytest.mark.asyncio
async def test_update_user(session):
    repo = UserRepository(session)

    # 1. Create and save a user
    user = User(
        full_name="Original Name",
        email="original@example.com",
        hashed_password="hashed_password",
    )
    saved_user = await repo.create(user)

    # 2. Change the user's full_name and email
    saved_user.full_name = "Updated Name"
    saved_user.email = "updated@example.com"

    # 3. Pass the updated user to repo.update()
    updated_user = await repo.update(saved_user)

    # 4. Assert that the returned object contains the new values
    assert updated_user is not None
    assert updated_user.id == saved_user.id
    assert updated_user.full_name == "Updated Name"
    assert updated_user.email == "updated@example.com"

    # 5. Retrieve the user again using get_by_id()
    retrieved_user = await repo.get_by_id(saved_user.id)

    # 6. Verify that the changes persisted
    assert retrieved_user is not None
    assert retrieved_user.full_name == "Updated Name"
    assert retrieved_user.email == "updated@example.com"



@pytest.mark.asyncio
async def test_update_nonexistent_user(session):
    repo = UserRepository(session)

    # 1. Create a User object with a random UUID
    nonexistent_user = User(
        id=uuid.uuid4(),
        full_name="Ghost User",
        email="ghost@example.com",
        hashed_password="hashed_password",
    )

    # 2. Call repo.update(user)
    result = await repo.update(nonexistent_user)

    # 3. Assert that the result is None
    assert result is None



@pytest.mark.asyncio
async def test_delete_existing_user(session):
    repo = UserRepository(session)

    # 1. Create and save a user
    user = User(
        full_name="Delete Me",
        email="delete@example.com",
        hashed_password="hashed_password",
    )
    saved_user = await repo.create(user)

    # 2. Call repo.delete(saved_user.id)
    result = await repo.delete(saved_user.id)

    # 3. Assert the result is True
    assert result is True

    # 4. Call repo.get_by_id(saved_user.id)
    deleted_user = await repo.get_by_id(saved_user.id)

    # 5. Assert the result is None
    assert deleted_user is None



@pytest.mark.asyncio
async def test_delete_nonexistent_user(session):
    repo = UserRepository(session)

    # 1. Generate a random UUID
    random_id = uuid.uuid4()

    # 2. Call repo.delete(random_id)
    result = await repo.delete(random_id)

    # 3. Assert the result is False
    assert result is False