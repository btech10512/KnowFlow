import pytest
import pytest_asyncio

from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel

from knowflowai.main import app
from knowflowai.api.deps import get_session


@pytest_asyncio.fixture
async def session():
    engine = create_async_engine(
        "sqlite+aiosqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

    TestingSessionLocal = sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )

    async with TestingSessionLocal() as session:
        yield session

    await engine.dispose()


@pytest_asyncio.fixture
async def client(session):
    async def override_get_session():
        yield session

    app.dependency_overrides[get_session] = override_get_session

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as test_client:
        yield test_client

    app.dependency_overrides.clear()


@pytest_asyncio.fixture
async def authenticated_user(client):
    response = await client.post(
        "/auth/register",
        json={
            "email": "conversation@example.com",
            "username": "conversation_user",
            "full_name": "Conversation User",
            "password": "TestPassword123!",
        },
    )

    assert response.status_code in (200, 201), response.text

    login_response = await client.post(
        "/auth/login",
        json={
            "email": "conversation@example.com",
            "password": "TestPassword123!",
        },
    )

    assert login_response.status_code == 200, login_response.text

    token = login_response.json()["access_token"]

    return {
        "token": token,
        "headers": {"Authorization": f"Bearer {token}"},
    }


@pytest.mark.asyncio
async def test_get_conversations_without_authentication(client):
    response = await client.get("/conversations/")

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_create_conversation(client, authenticated_user):
    response = await client.post(
        "/conversations/",
        json={"title": "My First Conversation"},
        headers=authenticated_user["headers"],
    )

    assert response.status_code == 201

    data = response.json()

    assert data["title"] == "My First Conversation"
    assert "id" in data
    assert "created_at" in data
    assert "updated_at" in data


@pytest.mark.asyncio
async def test_create_conversation_with_default_title(
    client,
    authenticated_user,
):
    response = await client.post(
        "/conversations/",
        json={},
        headers=authenticated_user["headers"],
    )

    assert response.status_code == 201
    assert response.json()["title"] == "New conversation"


@pytest.mark.asyncio
async def test_get_user_conversations(client, authenticated_user):
    headers = authenticated_user["headers"]

    # Create first conversation
    await client.post(
        "/conversations/",
        json={"title": "First Chat"},
        headers=headers,
    )

    # Create second conversation
    await client.post(
        "/conversations/",
        json={"title": "Second Chat"},
        headers=headers,
    )

    response = await client.get(
        "/conversations/",
        headers=headers,
    )

    assert response.status_code == 200

    conversations = response.json()

    assert len(conversations) == 2

    titles = [conversation["title"] for conversation in conversations]

    assert "First Chat" in titles
    assert "Second Chat" in titles

@pytest.mark.asyncio
async def test_get_conversation(client, authenticated_user):
    headers = authenticated_user["headers"]

    create_response = await client.post(
        "/conversations/",
        json={"title": "RAG Discussion"},
        headers=headers,
    )

    conversation_id = create_response.json()["id"]

    response = await client.get(
        f"/conversations/{conversation_id}",
        headers=headers,
    )

    assert response.status_code == 200
    assert response.json()["id"] == conversation_id
    assert response.json()["title"] == "RAG Discussion"


@pytest.mark.asyncio
async def test_get_nonexistent_conversation(client, authenticated_user):
    import uuid

    conversation_id = uuid.uuid4()

    response = await client.get(
        f"/conversations/{conversation_id}",
        headers=authenticated_user["headers"],
    )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "CONVERSATION_NOT_FOUND"


@pytest.mark.asyncio
async def test_user_cannot_access_another_users_conversation(client):
    # Register User A
    user_a = await client.post(
        "/auth/register",
        json={
            "email": "usera@example.com",
            "username": "user_a",
            "full_name": "User A",
            "password": "TestPassword123!",
        },
    )
    assert user_a.status_code in (200, 201), user_a.text

    # Login User A
    login_a = await client.post(
        "/auth/login",
        json={
            "email": "usera@example.com",
            "password": "TestPassword123!",
        },
    )
    assert login_a.status_code == 200, login_a.text

    headers_a = {
        "Authorization": f"Bearer {login_a.json()['access_token']}"
    }

    # User A creates a conversation
    create_response = await client.post(
        "/conversations/",
        json={"title": "Private Conversation"},
        headers=headers_a,
    )
    assert create_response.status_code == 201

    conversation_id = create_response.json()["id"]

    # Register User B
    user_b = await client.post(
        "/auth/register",
        json={
            "email": "userb@example.com",
            "username": "user_b",
            "full_name": "User B",
            "password": "TestPassword123!",
        },
    )
    assert user_b.status_code in (200, 201), user_b.text

    # Login User B
    login_b = await client.post(
        "/auth/login",
        json={
            "email": "userb@example.com",
            "password": "TestPassword123!",
        },
    )
    assert login_b.status_code == 200, login_b.text

    headers_b = {
        "Authorization": f"Bearer {login_b.json()['access_token']}"
    }

    # User B attempts to access User A's conversation
    response = await client.get(
        f"/conversations/{conversation_id}",
        headers=headers_b,
    )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "CONVERSATION_NOT_FOUND"


@pytest.mark.asyncio
async def test_rename_conversation(client, authenticated_user):
    headers = authenticated_user["headers"]

    create_response = await client.post(
        "/conversations/",
        json={"title": "Old Title"},
        headers=headers,
    )

    conversation_id = create_response.json()["id"]

    response = await client.patch(
        f"/conversations/{conversation_id}",
        json={"title": "Updated Title"},
        headers=headers,
    )

    assert response.status_code == 200
    assert response.json()["title"] == "Updated Title"
    assert response.json()["id"] == conversation_id


@pytest.mark.asyncio
async def test_user_cannot_rename_another_users_conversation(
    client,
    authenticated_user,
):
    # User A creates a conversation
    headers_a = authenticated_user["headers"]

    create_response = await client.post(
        "/conversations/",
        json={"title": "User A's Conversation"},
        headers=headers_a,
    )

    conversation_id = create_response.json()["id"]

    # Register and authenticate User B
    await client.post(
        "/auth/register",
        json={
            "email": "userb@example.com",
            "username": "user_b",
            "full_name": "User B",
            "password": "TestPassword123!",
        },
    )

    login_response = await client.post(
        "/auth/login",
        json={
            "email": "userb@example.com",
            "password": "TestPassword123!",
        },
    )

    headers_b = {
        "Authorization": f"Bearer {login_response.json()['access_token']}"
    }

    response = await client.patch(
        f"/conversations/{conversation_id}",
        json={"title": "Unauthorized Rename"},
        headers=headers_b,
    )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "CONVERSATION_NOT_FOUND"


@pytest.mark.asyncio
async def test_delete_conversation(client, authenticated_user):
    headers = authenticated_user["headers"]

    create_response = await client.post(
        "/conversations/",
        json={"title": "Conversation to Delete"},
        headers=headers,
    )

    conversation_id = create_response.json()["id"]

    delete_response = await client.delete(
        f"/conversations/{conversation_id}",
        headers=headers,
    )

    assert delete_response.status_code == 200
    assert delete_response.json()["message"] == "Conversation deleted successfully"

    # Verify it no longer exists
    get_response = await client.get(
        f"/conversations/{conversation_id}",
        headers=headers,
    )

    assert get_response.status_code == 404
    assert get_response.json()["error"]["code"] == "CONVERSATION_NOT_FOUND"


@pytest.mark.asyncio
async def test_user_cannot_delete_another_users_conversation(
    client,
    authenticated_user,
):
    # User A creates a conversation
    create_response = await client.post(
        "/conversations/",
        json={"title": "Private Conversation"},
        headers=authenticated_user["headers"],
    )

    conversation_id = create_response.json()["id"]

    # Register User B
    await client.post(
        "/auth/register",
        json={
            "email": "userb@example.com",
            "username": "user_b",
            "full_name": "User B",
            "password": "TestPassword123!",
        },
    )

    login_response = await client.post(
        "/auth/login",
        json={
            "email": "userb@example.com",
            "password": "TestPassword123!",
        },
    )

    headers_b = {
        "Authorization": f"Bearer {login_response.json()['access_token']}"
    }

    response = await client.delete(
        f"/conversations/{conversation_id}",
        headers=headers_b,
    )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "CONVERSATION_NOT_FOUND"

@pytest.mark.asyncio
async def test_get_conversation_messages(client, authenticated_user):
    headers = authenticated_user["headers"]

    create_response = await client.post(
        "/conversations/",
        json={"title": "Chat with Messages"},
        headers=headers,
    )

    conversation_id = create_response.json()["id"]

    response = await client.get(
        f"/conversations/{conversation_id}/messages",
        headers=headers,
    )

    assert response.status_code == 200
    assert response.json() == []

@pytest.mark.asyncio
async def test_user_cannot_access_another_users_messages(
    client,
    authenticated_user,
):
    # User A creates a conversation
    create_response = await client.post(
        "/conversations/",
        json={"title": "User A's Conversation"},
        headers=authenticated_user["headers"],
    )

    conversation_id = create_response.json()["id"]

    # Register User B
    await client.post(
        "/auth/register",
        json={
            "email": "userb@example.com",
            "username": "user_b",
            "full_name": "User B",
            "password": "TestPassword123!",
        },
    )

    login_response = await client.post(
        "/auth/login",
        json={
            "email": "userb@example.com",
            "password": "TestPassword123!",
        },
    )

    headers_b = {
        "Authorization": f"Bearer {login_response.json()['access_token']}"
    }

    response = await client.get(
        f"/conversations/{conversation_id}/messages",
        headers=headers_b,
    )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "CONVERSATION_NOT_FOUND"

@pytest.mark.asyncio
async def test_create_conversation_with_empty_title(client, authenticated_user):
    response = await client.post(
        "/conversations/",
        json={"title": ""},
        headers=authenticated_user["headers"],
    )

    assert response.status_code == 422

@pytest.mark.asyncio
async def test_create_conversation_with_long_title(client, authenticated_user):
    response = await client.post(
        "/conversations/",
        json={"title": "A" * 201},
        headers=authenticated_user["headers"],
    )

    assert response.status_code == 422

@pytest.mark.asyncio
async def test_get_conversation_with_invalid_uuid(client, authenticated_user):
    response = await client.get(
        "/conversations/not-a-valid-uuid",
        headers=authenticated_user["headers"],
    )

    assert response.status_code == 422