from knowflowai.schemas.user import UserCreate
import pytest
import uuid
from knowflowai.repositories.user_repository import UserRepository
from knowflowai.services.user_service import UserService
from knowflowai.exceptions.user_exceptions import UserAlreadyExistsError, UserNotFoundError, InvalidCredentialsError
from knowflowai.schemas.user import UserUpdate
import pytest
import pytest_asyncio

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from sqlmodel import SQLModel, StaticPool

from knowflowai.models import User, Document, Conversation, Message


@pytest_asyncio.fixture
async def session():
    engine = create_async_engine(
        "sqlite+aiosqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool
    )

    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

    async_session = sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False
    )

    async with async_session() as session:
        yield session

    await engine.dispose()
@pytest.fixture
def user_service(session):
    repository = UserRepository(session)
    return UserService(repository)

@pytest.mark.asyncio
async def test_register_user_success(user_service):
    user_data = UserCreate(
        full_name="Test User",
        email="test@example.com",
        password="password123"
    )

    result = await user_service.register_user(user_data)

    assert result.email == "test@example.com"
    assert result.full_name == "Test User"
    assert result.is_active is True
    assert result.id is not None
    assert not hasattr(result, "hashed_password")


@pytest.mark.asyncio
async def test_register_user_duplicate_email(user_service):
    user_data = UserCreate(
        full_name="Test User",
        email="test@example.com",
        password="password123"
    )

    await user_service.register_user(user_data)

    with pytest.raises(UserAlreadyExistsError):
        await user_service.register_user(user_data)


@pytest.mark.asyncio
async def test_register_user_hashes_password(user_service, session):
    user_data = UserCreate(
        full_name="Test User",
        email="hash@example.com",
        password="password123"
    )

    await user_service.register_user(user_data)

    repository = UserRepository(session)
    saved_user = await repository.get_by_email("hash@example.com")

    assert saved_user.hashed_password != "password123"


@pytest.mark.asyncio
async def test_get_user_by_id_success(user_service):
    user_data = UserCreate(
        full_name="Test User",
        email="getuser@example.com",
        password="password123"
    )

    created_user = await user_service.register_user(user_data)

    result = await user_service.get_user_by_id(created_user.id)

    assert result.id == created_user.id
    assert result.email == created_user.email


@pytest.mark.asyncio
async def test_get_user_by_id_not_found(user_service):
    with pytest.raises(UserNotFoundError):
        await user_service.get_user_by_id(uuid.uuid4())


@pytest.mark.asyncio
async def test_update_user_name(user_service):
    created_user = await user_service.register_user(
        UserCreate(
            full_name="Old Name",
            email="update@example.com",
            password="password123"
        )
    )

    result = await user_service.update_user(
        created_user.id,
        UserUpdate(full_name="New Name")
    )

    assert result.full_name == "New Name"
    assert result.email == "update@example.com"


@pytest.mark.asyncio
async def test_update_user_email(user_service):
    created_user = await user_service.register_user(
        UserCreate(
            full_name="Test User",
            email="old@example.com",
            password="password123"
        )
    )

    result = await user_service.update_user(
        created_user.id,
        UserUpdate(email="new@example.com")
    )

    assert result.email == "new@example.com"


@pytest.mark.asyncio
async def test_update_nonexistent_user(user_service):
    with pytest.raises(UserNotFoundError):
        await user_service.update_user(
            uuid.uuid4(),
            UserUpdate(full_name="New Name")
        )


@pytest.mark.asyncio
async def test_delete_user_success(user_service):
    created_user = await user_service.register_user(
        UserCreate(
            full_name="Delete User",
            email="delete@example.com",
            password="password123"
        )
    )

    result = await user_service.delete_user(created_user.id)

    assert result is True
    assert await user_service.user_repository.get_by_id(created_user.id) is None


@pytest.mark.asyncio
async def test_delete_nonexistent_user(user_service):
    with pytest.raises(UserNotFoundError):
        await user_service.delete_user(uuid.uuid4())

@pytest.mark.asyncio
async def test_authenticate_user_success(user_service):
    created_user = await user_service.register_user(
        UserCreate(
            full_name="Test User",
            email="test@example.com",
            password="password123"
        )
    )

    authenticated_user = await user_service.authenticate_user(
        email="test@example.com",
        password="password123"
    )

    assert authenticated_user.id == created_user.id
    assert authenticated_user.email == "test@example.com"
    assert authenticated_user.full_name == "Test User"
    assert not hasattr(authenticated_user, "hashed_password")


@pytest.mark.asyncio
async def test_authenticate_user_nonexistent_email(user_service):
    with pytest.raises(InvalidCredentialsError):
        await user_service.authenticate_user(
            email="unknown@example.com",
            password="password123"
        )


@pytest.mark.asyncio
async def test_authenticate_inactive_user(user_service):
    created_user = await user_service.register_user(
        UserCreate(
            full_name="Inactive User",
            email="inactive@example.com",
            password="password123"
        )
    )

    user = await user_service.user_repository.get_by_id(created_user.id)
    user.is_active = False

    await user_service.user_repository.update(user)
    await user_service.session.commit()

    with pytest.raises(InvalidCredentialsError):
        await user_service.authenticate_user(
            email="inactive@example.com",
            password="password123"
        )

@pytest.mark.asyncio
async def test_authenticate_user_wrong_password(user_service):
    await user_service.register_user(
        UserCreate(
            full_name="Test User",
            email="test@example.com",
            password="password123"
        )
    )

    with pytest.raises(InvalidCredentialsError):
        await user_service.authenticate_user(
            email="test@example.com",
            password="wrongpassword"
        )