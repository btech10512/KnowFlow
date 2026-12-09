
import uuid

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
from knowflowai.services.retrieval_service import RetrievalService


@pytest_asyncio.fixture
async def retrieval_setup(tmp_path):
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    async with engine.begin() as connection:
        await connection.run_sync(SQLModel.metadata.create_all)

    async with AsyncSession(engine, expire_on_commit=False) as session:
        user = User(
            full_name="Retrieval Test User",
            email=f"{uuid.uuid4()}@example.com",
            hashed_password="hashed_password",
        )
        user = await UserRepository(session).create(user)

        file_path = tmp_path / "retrieval_test.txt"
        file_path.write_text(
            "KnowFlowAI is a local Agentic RAG application. "
            "It uses FastAPI, SQLite, Ollama, embeddings, and Qdrant. "
            * 100,
            encoding="utf-8",
        )

        document = Document(
            filename="retrieval_test.txt",
            file_path=str(file_path),
            file_hash=str(uuid.uuid4()),
            user_id=user.id,
        )
        document = await DocumentRepository(session).create(document)

        vector_store = VectorStoreService(
            storage_path=str(tmp_path / "qdrant_storage")
        )

        embedding_service = EmbeddingService(
            model_name="nomic-embed-text"
        )

        ingestion_service = DocumentIngestionService(
            document_service=DocumentService(
                DocumentRepository(session)
            ),
            parser_service=DocumentParserService(),
            chunking_service=ChunkingService(),
            embedding_service=embedding_service,
            vector_store_service=vector_store,
            chunk_repository=DocumentChunkRepository(session),
        )

        retrieval_service = RetrievalService(
            embedding_service=embedding_service,
            vector_store_service=vector_store,
        )

        yield (
            ingestion_service,
            retrieval_service,
            document,
            user,
            vector_store,
        )

        vector_store.client.close()

    await engine.dispose()


@pytest.mark.asyncio
async def test_retrieve_relevant_document_chunks(retrieval_setup):
    (
        ingestion_service,
        retrieval_service,
        document,
        user,
        vector_store,
    ) = retrieval_setup

    # First, ingest the document.
    ingested_document = await ingestion_service.ingest_document(
        document_id=document.id,
        user_id=user.id,
    )

    assert ingested_document.status == DocumentStatus.COMPLETED

    # Now ask a question about its contents.
    results = retrieval_service.retrieve(
        question="Which technologies does KnowFlowAI use?",
        user_id=str(user.id),
        limit=5,
        document_id=str(document.id),
    )

    # Verify retrieval returned results.
    assert results.total_results > 0
    assert len(results.results) > 0

    # Verify every result belongs to the correct user and document.
    assert all(
        str(chunk.document_id) == str(document.id)
        for chunk in results.results
    )

    # Verify retrieved content is relevant.
    retrieved_text = " ".join(
        chunk.text for chunk in results.results
    ).lower()

    assert "fastapi" in retrieved_text
    assert "qdrant" in retrieved_text
    assert results.total_results == len(results.results)