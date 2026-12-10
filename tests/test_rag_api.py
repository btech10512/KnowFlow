
import uuid
from unittest.mock import MagicMock
from datetime import datetime, timedelta
import pytest
import pytest_asyncio
from knowflowai.schemas.evaluation import (
    ChunkEvaluation,
    RetrievalEvaluationSummary,
)
from httpx import AsyncClient, ASGITransport
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from sqlmodel import SQLModel, StaticPool

from knowflowai.main import app
from knowflowai.db.database import get_session
from knowflowai.api.deps import get_orchestration_service
from knowflowai.models import User
from knowflowai.schemas.rag import RAGResponse
from knowflowai.repositories.message_repository import MessageRepository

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
        retrieval_evaluation=None,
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
async def register_and_login(client, email):
    register_response = await client.post(
        "/auth/register",
        json={
            "full_name": "Conversational Test User",
            "email": email,
            "password": "password123",
        },
    )

    assert register_response.status_code == 201

    login_response = await client.post(
        "/auth/login",
        json={
            "email": email,
            "password": "password123",
        },
    )

    assert login_response.status_code == 200

    return login_response.json()["access_token"],uuid.UUID(register_response.json()["id"])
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
    assert user_a_response.status_code == 201
    user_a_id = user_a_response.json()["id"]

    # Register User B
    user_b_response = await client.post(
        "/auth/register",
        json={
            "full_name": "User B",
            "email": "userb@example.com",
            "password": "password123",
        },
    )
    assert user_b_response.status_code == 201
    user_b_id = user_b_response.json()["id"]

    # Login as User B
    login_response = await client.post(
        "/auth/login",
        json={
            "email": "userb@example.com",
            "password": "password123",
        },
    )
    assert login_response.status_code == 200

    token = login_response.json()["access_token"]

    # Send RAG query as User B
    response = await client.post(
        "/rag/query",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "query": "What is the main topic?",
            "limit": 5,
        },
    )

    assert response.status_code == 200

    # Verify orchestration receives User B's ID, not User A's.
    mock_orchestration_service.answer.assert_called_once()

    call_kwargs = mock_orchestration_service.answer.call_args.kwargs

    assert call_kwargs["user_id"] == user_b_id
    assert call_kwargs["user_id"] != user_a_id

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

@pytest.mark.asyncio
async def test_conversational_rag_query_and_persistence(
    client,
    session,
    mock_orchestration_service,
):
    from knowflowai.repositories.conversation_repository import (
        ConversationRepository,
    )
    from knowflowai.services.conversation_service import ConversationService

    token, user_id = await register_and_login(
        client,
        "conversation@example.com",
    )

    conversation_service = ConversationService(
        session=session,
        conversation_repository=ConversationRepository(session),
        message_repository=MessageRepository(session),
    )

    conversation = await conversation_service.create_conversation(
        user_id,
        "RAG conversation",
    )

    url = f"/rag/conversations/{conversation.id}/query"
    headers = {"Authorization": f"Bearer {token}"}

    # First question
    first_response = await client.post(
        url,
        headers=headers,
        json={"query": "What is RAG?", "limit": 5},
    )
    assert first_response.status_code == 200
    # first_messages = await MessageRepository(session).get_by_conversation_id(
    # conversation.id
    # )
    # for message in first_messages:
    #     print(
    #         message.sender,
    #         message.created_at,
    #         message.id,
    #     )
    # Second question is a follow-up
    second_response = await client.post(
        url,
        headers=headers,
        json={"query": "Explain it more simply.", "limit": 5},
    )

    assert second_response.status_code == 200

    # Verify history passed to orchestration on second request.
    second_call = mock_orchestration_service.answer.call_args_list[1]
    history = second_call.kwargs["conversation_history"]

    assert len(history) == 2
    assert history[0].sender == "user"
    assert history[0].content == "What is RAG?"
    assert history[1].sender == "assistant"
    assert history[1].content == (
        "The document discusses machine learning."
    )

    # Verify all four messages were persisted.
    messages = await MessageRepository(session).get_by_conversation_id(
        conversation.id
    )
    for message in messages:
        print(
            message.sender,
            message.created_at,
            message.id,
        )

    assert len(messages) == 4
    assert [message.sender for message in messages] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]

@pytest.mark.asyncio
async def test_conversational_rag_without_authentication(
    client,
    mock_orchestration_service,
):
    response = await client.post(
        f"/rag/conversations/{uuid.uuid4()}/query",
        json={"query": "What is RAG?", "limit": 5},
    )

    assert response.status_code == 401
    mock_orchestration_service.answer.assert_not_called()

@pytest.mark.asyncio
async def test_conversational_rag_rejects_another_users_conversation(
    client,
    session,
    mock_orchestration_service,
):
    from knowflowai.repositories.conversation_repository import (
        ConversationRepository,
    )
    from knowflowai.services.conversation_service import ConversationService

    token_a, user_a_id = await register_and_login(
        client,
        "owner@example.com",
    )

    token_b, _ = await register_and_login(
        client,
        "another@example.com",
    )

    conversation_service = ConversationService(
        session=session,
        conversation_repository=ConversationRepository(session),
        message_repository=MessageRepository(session),
    )

    conversation = await conversation_service.create_conversation(
        user_a_id,
        "Private conversation",
    )

    response = await client.post(
        f"/rag/conversations/{conversation.id}/query",
        headers={"Authorization": f"Bearer {token_b}"},
        json={"query": "Show me the history.", "limit": 5},
    )

    assert response.status_code == 404
    mock_orchestration_service.answer.assert_not_called()

@pytest.mark.asyncio
async def test_conversational_rag_does_not_persist_when_orchestration_fails(
    client,
    session,
    mock_orchestration_service,
):
    from knowflowai.repositories.conversation_repository import (
        ConversationRepository,
    )
    from knowflowai.services.conversation_service import ConversationService
    from knowflowai.services.conversational_rag_service import (
        ConversationalRAGService,
    )
    from knowflowai.schemas.rag import RAGRequest

    token, user_id = await register_and_login(
        client,
        "orchestration-failure@example.com",
    )

    conversation_service = ConversationService(
        session=session,
        conversation_repository=ConversationRepository(session),
        message_repository=MessageRepository(session),
    )

    conversation = await conversation_service.create_conversation(
        user_id,
        "Failure test",
    )

    mock_orchestration_service.answer.side_effect = RuntimeError(
        "LLM service unavailable"
    )

    conversational_rag_service = ConversationalRAGService(
        conversation_service=conversation_service,
        orchestration_service=mock_orchestration_service,
        history_limit=20,
    )

    with pytest.raises(RuntimeError, match="LLM service unavailable"):
        await conversational_rag_service.answer(
            request=RAGRequest(
                query="What is RAG?",
                limit=5,
            ),
            user_id=user_id,
            conversation_id=conversation.id,
        )

    messages = await MessageRepository(session).get_by_conversation_id(
        conversation.id
    )

    assert messages == []

@pytest.mark.asyncio
async def test_conversational_rag_uses_configured_history_limit(
    session,
    mock_orchestration_service,
):
    from unittest.mock import AsyncMock
    from uuid import uuid4

    from knowflowai.services.conversational_rag_service import (
        ConversationalRAGService,
    )
    from knowflowai.schemas.rag import RAGRequest

    conversation_service = MagicMock()
    conversation_service.get_conversation_messages = AsyncMock(return_value=[])
    conversation_service.create_message_pair = AsyncMock()

    service = ConversationalRAGService(
        conversation_service=conversation_service,
        orchestration_service=mock_orchestration_service,
        history_limit=20,
    )

    await service.answer(
        request=RAGRequest(query="What is RAG?"),
        user_id=uuid4(),
        conversation_id=uuid4(),
    )

    conversation_service.get_conversation_messages.assert_awaited_once()

    call_kwargs = (
        conversation_service.get_conversation_messages.await_args.kwargs
    )

    assert call_kwargs["limit"] == 20


@pytest.mark.asyncio
async def test_rag_query_returns_retrieval_evaluation_metrics(
    client,
    mock_orchestration_service,
):
    token, _ = await register_and_login(
        client,
        "evaluation@example.com",
    )

    mock_orchestration_service.answer.return_value = RAGResponse(
        query="What is RAG?",
        answer="RAG retrieves relevant information.",
        sources=[],
        total_sources=0,
        retrieval_evaluation=RetrievalEvaluationSummary(
            total_chunks=3,
            relevant_chunks=2,
            rejected_chunks=1,
            evaluations=[
                ChunkEvaluation(
                    chunk_position=0,
                    is_relevant=True,
                    reason="Explains RAG.",
                ),
                ChunkEvaluation(
                    chunk_position=1,
                    is_relevant=True,
                    reason="Explains retrieval.",
                ),
                ChunkEvaluation(
                    chunk_position=2,
                    is_relevant=False,
                    reason="Unrelated content.",
                ),
            ],
        ),
    )

    response = await client.post(
        "/rag/query",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "query": "What is RAG?",
            "limit": 5,
        },
    )

    assert response.status_code == 200

    data = response.json()
    evaluation = data["retrieval_evaluation"]

    assert evaluation["total_chunks"] == 3
    assert evaluation["relevant_chunks"] == 2
    assert evaluation["rejected_chunks"] == 1
    assert len(evaluation["evaluations"]) == 3

    assert evaluation["evaluations"][0]["is_relevant"] is True
    assert evaluation["evaluations"][2]["is_relevant"] is False


@pytest.mark.asyncio
async def test_conversational_rag_returns_retrieval_evaluation_metrics(
    client,
    session,
    mock_orchestration_service,
):
    from knowflowai.repositories.conversation_repository import (
        ConversationRepository,
    )
    from knowflowai.services.conversation_service import ConversationService

    token, user_id = await register_and_login(
        client,
        "conversation-evaluation@example.com",
    )

    conversation_service = ConversationService(
        session=session,
        conversation_repository=ConversationRepository(session),
        message_repository=MessageRepository(session),
    )

    conversation = await conversation_service.create_conversation(
        user_id,
        "Evaluation metrics test",
    )

    mock_orchestration_service.answer.return_value = RAGResponse(
        query="What is RAG?",
        answer="RAG retrieves relevant information.",
        sources=[],
        total_sources=0,
        retrieval_evaluation=RetrievalEvaluationSummary(
            total_chunks=3,
            relevant_chunks=2,
            rejected_chunks=1,
            evaluations=[
                ChunkEvaluation(
                    chunk_position=0,
                    is_relevant=True,
                    reason="Explains RAG.",
                ),
                ChunkEvaluation(
                    chunk_position=1,
                    is_relevant=True,
                    reason="Explains retrieval.",
                ),
                ChunkEvaluation(
                    chunk_position=2,
                    is_relevant=False,
                    reason="Unrelated content.",
                ),
            ],
        ),
    )

    response = await client.post(
        f"/rag/conversations/{conversation.id}/query",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "query": "What is RAG?",
            "limit": 5,
        },
    )

    assert response.status_code == 200

    data = response.json()
    evaluation = data["retrieval_evaluation"]

    assert evaluation["total_chunks"] == 3
    assert evaluation["relevant_chunks"] == 2
    assert evaluation["rejected_chunks"] == 1
    assert len(evaluation["evaluations"]) == 3

    assert evaluation["evaluations"][0]["is_relevant"] is True
    assert evaluation["evaluations"][2]["is_relevant"] is False