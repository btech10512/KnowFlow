
import uuid
from unittest.mock import AsyncMock
import pytest
import pytest_asyncio

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel

from knowflowai.models.user import User
from knowflowai.models.document import Document, DocumentStatus

from knowflowai.repositories.user_repository import UserRepository
from knowflowai.repositories.document_repository import DocumentRepository
from knowflowai.repositories.document_chunk_repository import (
    DocumentChunkRepository,
)

from knowflowai.services.document_service import DocumentService
from knowflowai.services.document_ingestion_service import (
    DocumentIngestionService,
)
from knowflowai.services.document_parser_service import DocumentParserService
from knowflowai.services.chunking_service import ChunkingService
from knowflowai.services.embedding_service import EmbeddingService
from knowflowai.services.vector_store_service import VectorStoreService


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


@pytest_asyncio.fixture
async def ingestion_service(session, tmp_path):
    user = User(
        full_name="Integration Test User",
        email=f"{uuid.uuid4()}@example.com",
        hashed_password="hashed_password",
    )

    user = await UserRepository(session).create(user)

    file_path = tmp_path / "integration_test.txt"
    file_path.write_text(
        "KnowFlowAI is a local Agentic RAG application. "
        "It uses FastAPI, SQLite, Ollama, embeddings, and Qdrant. "
        * 100,
        encoding="utf-8",
    )

    document = Document(
        filename="integration_test.txt",
        file_path=str(file_path),
        file_hash=str(uuid.uuid4()),
        user_id=user.id,
    )

    document = await DocumentRepository(session).create(document)

    vector_store = VectorStoreService(
        storage_path=str(tmp_path / "qdrant_storage")
    )

    service = DocumentIngestionService(
        document_service=DocumentService(
            DocumentRepository(session)
        ),
        parser_service=DocumentParserService(),
        chunking_service=ChunkingService(),
        embedding_service=EmbeddingService(
            model_name="nomic-embed-text"
        ),
        vector_store_service=vector_store,
        chunk_repository=DocumentChunkRepository(session),
    )

    yield service, document, user, vector_store

    vector_store.client.close()


@pytest.mark.asyncio
async def test_complete_document_ingestion(ingestion_service):
    service, document, user, vector_store = ingestion_service

    # Execute the real ingestion pipeline
    result = await service.ingest_document(
        document_id=document.id,
        user_id=user.id,
    )

    # 1. Verify document status
    assert result.status == DocumentStatus.COMPLETED

    # 2. Verify total chunks
    assert result.total_chunks > 0

    # 3. Verify chunk metadata in SQLite
    saved_chunks = await service.chunk_repository.get_by_document_id(
        document.id
    )

    assert len(saved_chunks) == result.total_chunks

    # 4. Verify chunk indexes
    indexes = [chunk.chunk_index for chunk in saved_chunks]

    assert indexes == list(range(result.total_chunks))

    # 5. Verify vectors exist in Qdrant
    points, _ = vector_store.client.scroll(
        collection_name=vector_store.COLLECTION_NAME,
        scroll_filter=None,
        limit=1000,
        with_payload=True,
        with_vectors=False,
    )

    document_points = [
        point for point in points
        if point.payload.get("document_id") == str(document.id)
        and point.payload.get("user_id") == str(user.id)
    ]

    assert len(document_points) == result.total_chunks



@pytest.mark.asyncio
async def test_qdrant_cleanup_when_metadata_persistence_fails(
    ingestion_service,
):
    service, document, user, vector_store = ingestion_service

    # Simulate SQLite metadata persistence failure.
    service._save_chunk_metadata = AsyncMock(
        side_effect=RuntimeError("SQLite metadata persistence failed")
    )

    with pytest.raises(
        RuntimeError,
        match="SQLite metadata persistence failed",
    ):
        await service.ingest_document(
            document_id=document.id,
            user_id=user.id,
        )

    # Verify the document is marked FAILED.
    updated_document = await service.document_service.get_document_by_id(
        document_id=document.id,
        user_id=user.id,
    )

    assert updated_document.status == DocumentStatus.FAILED

    # Verify SQLite contains no chunk metadata.
    saved_chunks = await service.chunk_repository.get_by_document_id(
        document.id
    )

    assert saved_chunks == []

    # Verify Qdrant contains no vectors for this document.
    points, _ = vector_store.client.scroll(
        collection_name=vector_store.COLLECTION_NAME,
        scroll_filter=None,
        limit=1000,
        with_payload=True,
        with_vectors=False,
    )

    document_points = [
        point for point in points
        if point.payload.get("document_id") == str(document.id)
        and point.payload.get("user_id") == str(user.id)
    ]

    assert document_points == []


@pytest.mark.asyncio
async def test_vector_search_isolated_between_users(ingestion_service):
    service, document, user, vector_store = ingestion_service

    user_a_id = str(user.id)
    user_b_id = str(uuid.uuid4())

    document_a_id = str(uuid.uuid4())
    document_b_id = str(uuid.uuid4())

    # Create two vectors belonging to different users.
    embedding = [0.1] * 768

    vector_store.store_embedding(
        text="Private information belonging to User A",
        embedding=embedding,
        document_id=document_a_id,
        user_id=user_a_id,
        chunk_index=0,
    )

    vector_store.store_embedding(
        text="Private information belonging to User B",
        embedding=embedding,
        document_id=document_b_id,
        user_id=user_b_id,
        chunk_index=0,
    )

    # Search as User A.
    results_a = vector_store.search(
        query_embedding=embedding,
        user_id=user_a_id,
        limit=10,
    )

    # Search as User B.
    results_b = vector_store.search(
        query_embedding=embedding,
        user_id=user_b_id,
        limit=10,
    )

    # Each user should retrieve only their own vectors.
    assert len(results_a) == 1
    assert len(results_b) == 1

    assert all(
        point.payload["user_id"] == user_a_id
        for point in results_a
    )

    assert all(
        point.payload["user_id"] == user_b_id
        for point in results_b
    )
