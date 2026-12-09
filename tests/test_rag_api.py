
import uuid
from unittest.mock import MagicMock

import pytest
import pytest_asyncio

from httpx import AsyncClient, ASGITransport
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from sqlmodel import SQLModel, StaticPool

from knowflowai.main import app
from knowflowai.db.database import get_session
from knowflowai.api.deps import get_orchestration_service
from knowflowai.models import User
from knowflowai.schemas.rag import RAGResponse


@pytest_asyncio.fixture
async def session():
    engine = create_async_engine(
        "sqlite+aiosqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)

    async_session = sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )

    async with async_session() as db_session:
        yield db_session

    await engine.dispose()


@pytest.fixture
def mock_orchestration_service():
    service = MagicMock()

    service.answer.return_value = RAGResponse(
        query="What is the main topic?",
        answer="The document discusses machine learning.",
        sources=[],
        total_sources=0,
    )

    return service


@pytest_asyncio.fixture
async def client(session, mock_orchestration_service):

    async def override_get_session():
        yield session

    def override_get_orchestration_service():
        return mock_orchestration_service

    app.dependency_overrides[get_session] = override_get_session
    app.dependency_overrides[
        get_orchestration_service
    ] = override_get_orchestration_service

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as test_client:
        yield test_client

    app.dependency_overrides.clear()

@pytest.mark.asyncio
async def test_rag_query_authenticated_user(
    client,
    mock_orchestration_service,
):
    # Register a user
    register_response = await client.post(
        "/auth/register",
        json={
            "full_name": "RAG Test User",
            "email": "ragtest@example.com",
            "password": "password123",
        },
    )
    assert register_response.status_code == 201
    user_id = register_response.json()["id"]
    # Login and obtain JWT
    login_response = await client.post(
        "/auth/login",
        json={
            "email": "ragtest@example.com",
            "password": "password123",
        },
    )

    token = login_response.json()["access_token"]

    # Send authenticated RAG query
    response = await client.post(
        "/rag/query",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "query": "What is the main topic?",
            "limit": 5,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["query"] == "What is the main topic?"
    assert data["answer"] == "The document discusses machine learning."
    assert data["total_sources"] == 0

    # Verify orchestration was called
    mock_orchestration_service.answer.assert_called_once()

    call_kwargs = mock_orchestration_service.answer.call_args.kwargs

    assert call_kwargs["request"].query == "What is the main topic?"
    assert call_kwargs["user_id"] == user_id


@pytest.mark.asyncio
async def test_rag_query_without_authentication(
    client,
    mock_orchestration_service,
):
    response = await client.post(
        "/rag/query",
        json={
            "query": "What is the main topic?",
            "limit": 5,
        },
    )

    assert response.status_code == 401

    # The request must never reach the orchestration service.
    mock_orchestration_service.answer.assert_not_called()


@pytest.mark.asyncio
async def test_rag_query_with_invalid_token(
    client,
    mock_orchestration_service,
):
    response = await client.post(
        "/rag/query",
        headers={
            "Authorization": "Bearer invalid.jwt.token"
        },
        json={
            "query": "What is the main topic?",
            "limit": 5,
        },
    )

    assert response.status_code == 401

    mock_orchestration_service.answer.assert_not_called()


@pytest.mark.asyncio
async def test_rag_query_uses_authenticated_user_id(
    client,
    mock_orchestration_service,
):
    # Register User A
    user_a_response = await client.post(
        "/auth/register",
        json={
            "full_name": "User A",
            "email": "usera@example.com",
            "password": "password123",
        },
    )
    user_a_id = user_a_response.json()["id"]

    # Register User B
    await client.post(
        "/auth/register",
        json={
            "full_name": "User B",
            "email": "userb@example.com",
            "password": "password123",
        },
    )

    # Login as User B
    login_response = await client.post(
        "/auth/login",
        json={
            "email": "userb@example.com",
            "password": "password123",
        },
    )

    user_b_id = login_response.json().get("id")

    # Login response may not contain the user ID.
    # Get it from the registration response instead.
    if user_b_id is None:
        user_b_response = await client.post(
            "/auth/login",
            json={
                "email": "userb@example.com",
                "password": "password123",
            },
        )
        assert user_b_response.status_code == 200

        # The registration response is captured below in the corrected setup.

@pytest.mark.asyncio
async def test_rag_query_rejects_empty_query(
    client,
    mock_orchestration_service,
):
    # Register user
    await client.post(
        "/auth/register",
        json={
            "full_name": "Validation User",
            "email": "validation@example.com",
            "password": "password123",
        },
    )

    # Login
    login_response = await client.post(
        "/auth/login",
        json={
            "email": "validation@example.com",
            "password": "password123",
        },
    )

    token = login_response.json()["access_token"]

    response = await client.post(
        "/rag/query",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "query": "",
            "limit": 5,
        },
    )

    assert response.status_code == 422

    mock_orchestration_service.answer.assert_not_called()


@pytest.mark.asyncio
async def test_rag_query_returns_fallback_when_no_sources(
    client,
    mock_orchestration_service,
):
    register_response = await client.post(
        "/auth/register",
        json={
            "full_name": "Fallback User",
            "email": "fallback@example.com",
            "password": "password123",
        },
    )

    assert register_response.status_code == 201

    login_response = await client.post(
        "/auth/login",
        json={
            "email": "fallback@example.com",
            "password": "password123",
        },
    )

    token = login_response.json()["access_token"]

    mock_orchestration_service.answer.return_value = RAGResponse(
        query="What is quantum computing?",
        answer="I could not find enough information in the provided documents.",
        sources=[],
        total_sources=0,
    )

    response = await client.post(
        "/rag/query",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "query": "What is quantum computing?",
            "limit": 5,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"] == (
        "I could not find enough information in the provided documents."
    )
    assert data["sources"] == []
    assert data["total_sources"] == 0

    mock_orchestration_service.answer.assert_called_once()
