from unittest.mock import MagicMock, AsyncMock
import uuid
import pytest
import pytest_asyncio

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel

from knowflowai.models.user import User
from knowflowai.models.document import Document, DocumentChunk, DocumentStatus
from knowflowai.repositories.user_repository import UserRepository
from knowflowai.repositories.document_repository import DocumentRepository
from knowflowai.repositories.document_chunk_repository import DocumentChunkRepository

from knowflowai.services.document_service import DocumentService
from knowflowai.services.document_ingestion_service import DocumentIngestionService

from knowflowai.services.document_parser_service import DocumentParserService
from knowflowai.services.chunking_service import ChunkingService
from knowflowai.services.embedding_service import EmbeddingService
from knowflowai.services.vector_store_service import VectorStoreService

from knowflowai.exceptions.document_exceptions import DocumentNotFoundError, DocumentAlreadyProcessingError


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


async def create_test_user(session, email="owner@example.com"):
    repo = UserRepository(session)

    user = User(
        full_name="Document Owner",
        email=email,
        hashed_password="hashed_password",
    )

    return await repo.create(user)


def create_test_document(user_id):
    return Document(
        filename="sample.pdf",
        file_path="data/uploads/sample.pdf",
        file_hash="sample-hash",
        user_id=user_id,
    )


def create_ingestion_service(session):
    document_repository = DocumentRepository(session)
    document_service = DocumentService(document_repository)

    vector_store_service = MagicMock(spec=VectorStoreService)

    return DocumentIngestionService(
        document_service=document_service,
        parser_service=DocumentParserService(),
        chunking_service=ChunkingService(),
        embedding_service=EmbeddingService(),
        vector_store_service=vector_store_service,
        chunk_repository=DocumentChunkRepository(session),
    )


@pytest.mark.asyncio
async def test_get_document_success(session):
    user = await create_test_user(session)
    document = await DocumentRepository(session).create(
        create_test_document(user.id)
    )

    service = create_ingestion_service(session)

    result = await service._get_document(document.id, user.id)

    assert result.id == document.id
    assert result.user_id == user.id


@pytest.mark.asyncio
async def test_get_document_not_found(session):
    user = await create_test_user(session)
    service = create_ingestion_service(session)

    with pytest.raises(DocumentNotFoundError):
        await service._get_document(uuid.uuid4(), user.id)


@pytest.mark.asyncio
async def test_get_document_wrong_owner(session):
    owner = await create_test_user(session, "owner@example.com")
    another_user = await create_test_user(session, "another@example.com")

    document = await DocumentRepository(session).create(
        create_test_document(owner.id)
    )

    service = create_ingestion_service(session)

    with pytest.raises(DocumentNotFoundError):
        await service._get_document(document.id, another_user.id)


@pytest.mark.asyncio
async def test_mark_processing_success(session):
    user = await create_test_user(session)
    document = await DocumentRepository(session).create(
        create_test_document(user.id)
    )

    service = create_ingestion_service(session)

    result = await service._mark_processing(document.id)

    from knowflowai.models.document import DocumentStatus

    assert result.status == DocumentStatus.PROCESSING


@pytest.mark.asyncio
async def test_mark_processing_document_not_found(session):
    service = create_ingestion_service(session)

    with pytest.raises(DocumentAlreadyProcessingError):
        await service._mark_processing(uuid.uuid4())


@pytest.mark.asyncio
async def test_extract_text_success(session, tmp_path):
    user = await create_test_user(session)

    file_path = tmp_path / "sample.txt"
    file_path.write_text("Hello KnowFlowAI", encoding="utf-8")

    document = create_test_document(user.id)
    document.file_path = str(file_path)

    service = create_ingestion_service(session)

    result = service._extract_text(document)

    assert result == "Hello KnowFlowAI"


@pytest.mark.asyncio
async def test_extract_text_file_not_found(session):
    user = await create_test_user(session)
    document = create_test_document(user.id)

    service = create_ingestion_service(session)

    with pytest.raises(FileNotFoundError):
        service._extract_text(document)



@pytest.mark.asyncio
async def test_create_chunks_success(session):
    service = create_ingestion_service(session)

    text = "KnowFlowAI is an Agentic RAG project. " * 100

    result = service._create_chunks(text)

    assert len(result) > 1
    assert all(isinstance(chunk, str) for chunk in result)
    assert all(chunk.strip() for chunk in result)


@pytest.mark.asyncio
async def test_create_chunks_empty_text(session):
    service = create_ingestion_service(session)

    result = service._create_chunks("")

    assert result == []


@pytest.mark.asyncio
async def test_generate_embeddings_success(session):
    service = create_ingestion_service(session)

    chunks = ["First chunk", "Second chunk"]

    expected_embeddings = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
    ]

    service.embedding_service.generate_embeddings = MagicMock(
        return_value=expected_embeddings
    )

    result = service._generate_embeddings(chunks)

    assert result == expected_embeddings
    service.embedding_service.generate_embeddings.assert_called_once_with(chunks)


@pytest.mark.asyncio
async def test_generate_embeddings_empty_chunks(session):
    service = create_ingestion_service(session)

    service.embedding_service.generate_embeddings = MagicMock(
        return_value=[]
    )

    result = service._generate_embeddings([])

    assert result == []
    service.embedding_service.generate_embeddings.assert_called_once_with([])



@pytest.mark.asyncio
async def test_store_embeddings_success(session):
    service = create_ingestion_service(session)

    document_id = uuid.uuid4()
    user_id = uuid.uuid4()

    chunks = ["First chunk", "Second chunk"]
    embeddings = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
    ]
    expected_ids = ["point-1", "point-2"]

    service.vector_store_service.store_embeddings.return_value = expected_ids

    result = service._store_embeddings(
        chunks=chunks,
        embeddings=embeddings,
        document_id=document_id,
        user_id=user_id,
    )

    assert result == expected_ids

    service.vector_store_service.store_embeddings.assert_called_once_with(
        texts=chunks,
        embeddings=embeddings,
        document_id=document_id,
        user_id=user_id,
    )


@pytest.mark.asyncio
async def test_store_embeddings_empty_chunks(session):
    service = create_ingestion_service(session)

    document_id = uuid.uuid4()
    user_id = uuid.uuid4()

    service.vector_store_service.store_embeddings.return_value = []

    result = service._store_embeddings(
        chunks=[],
        embeddings=[],
        document_id=document_id,
        user_id=user_id,
    )

    assert result == []

    service.vector_store_service.store_embeddings.assert_called_once_with(
        texts=[],
        embeddings=[],
        document_id=document_id,
        user_id=user_id,
    )


import hashlib


@pytest.mark.asyncio
async def test_save_chunk_metadata_success(session):
    user = await create_test_user(session)

    document = await DocumentRepository(session).create(
        create_test_document(user.id)
    )

    service = create_ingestion_service(session)

    chunks = [
        "First chunk of text",
        "Second chunk of text",
        "Third chunk of text",
    ]

    result = await service._save_chunk_metadata(
        chunks=chunks,
        document_id=document.id,
    )

    assert len(result) == 3

    for index, record in enumerate(result):
        expected_hash = hashlib.sha256(
            chunks[index].encode("utf-8")
        ).hexdigest()

        assert record.document_id == document.id
        assert record.chunk_index == index
        assert record.content_hash == expected_hash
        assert record.id is not None


@pytest.mark.asyncio
async def test_save_chunk_metadata_empty_chunks(session):
    service = create_ingestion_service(session)

    result = await service._save_chunk_metadata(
        chunks=[],
        document_id=uuid.uuid4(),
    )

    assert result == []


@pytest.mark.asyncio
async def test_ingest_document_success(session):
    user = await create_test_user(session)

    document = await DocumentRepository(session).create(
        create_test_document(user.id)
    )

    service = create_ingestion_service(session)

    service._extract_text = MagicMock(
        return_value="KnowFlowAI is an Agentic RAG project."
    )

    service._create_chunks = MagicMock(
        return_value=["First chunk", "Second chunk"]
    )

    service._generate_embeddings = MagicMock(
        return_value=[
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
        ]
    )

    service._store_embeddings = MagicMock(
        return_value=["point-1", "point-2"]
    )

    result = await service.ingest_document(
        document_id=document.id,
        user_id=user.id,
    )

    assert result.status == DocumentStatus.COMPLETED
    assert result.total_chunks == 2

    saved_chunks = await service.chunk_repository.get_by_document_id(
        document.id
    )

    assert len(saved_chunks) == 2
    assert saved_chunks[0].chunk_index == 0
    assert saved_chunks[1].chunk_index == 1

    service._store_embeddings.assert_called_once()


@pytest.mark.asyncio
async def test_ingest_document_parser_failure(session):
    user = await create_test_user(session)

    document = await DocumentRepository(session).create(
        create_test_document(user.id)
    )

    service = create_ingestion_service(session)

    service._extract_text = MagicMock(
        side_effect=RuntimeError("Parser failed")
    )

    with pytest.raises(RuntimeError, match="Parser failed"):
        await service.ingest_document(
            document_id=document.id,
            user_id=user.id,
        )

    updated_document = await DocumentRepository(session).get_by_id(
        document.id
    )

    assert updated_document.status == DocumentStatus.FAILED

@pytest.mark.asyncio
async def test_ingest_document_metadata_failure_cleans_up_vectors(session):
    user = await create_test_user(session)

    document = await DocumentRepository(session).create(
        create_test_document(user.id)
    )

    service = create_ingestion_service(session)

    # Simulate successful parsing, chunking and embedding
    service._extract_text = MagicMock(
        return_value="KnowFlowAI is an Agentic RAG project."
    )

    service._create_chunks = MagicMock(
        return_value=["First chunk", "Second chunk"]
    )

    service._generate_embeddings = MagicMock(
        return_value=[
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
        ]
    )

    service._store_embeddings = MagicMock(
        return_value=["point-1", "point-2"]
    )

    # Simulate SQLite metadata persistence failure
    service._save_chunk_metadata = AsyncMock(
        side_effect=RuntimeError("Metadata save failed")
    )

    with pytest.raises(RuntimeError, match="Metadata save failed"):
        await service.ingest_document(
            document_id=document.id,
            user_id=user.id,
        )

    # 1. Verify Qdrant cleanup was attempted
    service.vector_store_service.delete_document_vectors.assert_called_once_with(
        document_id=str(document.id),
        user_id=str(user.id),
    )

    # 2. Verify document status is FAILED
    updated_document = await DocumentRepository(session).get_by_id(
        document.id
    )

    assert updated_document.status == DocumentStatus.FAILED

    # 3. Verify no chunk metadata was persisted
    saved_chunks = await service.chunk_repository.get_by_document_id(
        document.id
    )

    assert saved_chunks == []


@pytest.mark.asyncio
async def test_ingest_document_embedding_failure(session):
    user = await create_test_user(session)
    document = await DocumentRepository(session).create(
        create_test_document(user.id)
    )

    service = create_ingestion_service(session)

    service._extract_text = MagicMock(
        return_value="KnowFlowAI is an Agentic RAG project."
    )
    service._create_chunks = MagicMock(
        return_value=["First chunk", "Second chunk"]
    )
    service._generate_embeddings = MagicMock(
        side_effect=RuntimeError("Embedding generation failed")
    )

    with pytest.raises(RuntimeError, match="Embedding generation failed"):
        await service.ingest_document(
            document_id=document.id,
            user_id=user.id,
        )

    updated_document = await DocumentRepository(session).get_by_id(
        document.id
    )

    assert updated_document.status == DocumentStatus.FAILED

    service.vector_store_service.delete_document_vectors.assert_not_called()

@pytest.mark.asyncio
async def test_ingest_document_vector_storage_failure(session):
    user = await create_test_user(session)
    document = await DocumentRepository(session).create(
        create_test_document(user.id)
    )

    service = create_ingestion_service(session)

    service._extract_text = MagicMock(
        return_value="KnowFlowAI is an Agentic RAG project."
    )
    service._create_chunks = MagicMock(
        return_value=["First chunk", "Second chunk"]
    )
    service._generate_embeddings = MagicMock(
        return_value=[
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
        ]
    )

    service.vector_store_service.store_embeddings.side_effect = (
        RuntimeError("Qdrant storage failed")
    )

    with pytest.raises(RuntimeError, match="Qdrant storage failed"):
        await service.ingest_document(
            document_id=document.id,
            user_id=user.id,
        )

    updated_document = await DocumentRepository(session).get_by_id(
        document.id
    )

    assert updated_document.status == DocumentStatus.FAILED

    service.vector_store_service.delete_document_vectors.assert_called_once_with(
        document_id=str(document.id),
        user_id=str(user.id),
    )


@pytest.mark.asyncio
async def test_ingest_document_completion_failure(session):
    user = await create_test_user(session)
    document = await DocumentRepository(session).create(
        create_test_document(user.id)
    )

    # Save scalar IDs before rollback can expire ORM objects.
    user_id = user.id
    document_id = document.id

    service = create_ingestion_service(session)

    service._extract_text = MagicMock(
        return_value="KnowFlowAI is an Agentic RAG project."
    )
    service._create_chunks = MagicMock(
        return_value=["First chunk", "Second chunk"]
    )
    service._generate_embeddings = MagicMock(
        return_value=[
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
        ]
    )
    service._store_embeddings = MagicMock(
        return_value=["point-1", "point-2"]
    )

    service._mark_completed = AsyncMock(
        side_effect=RuntimeError("Could not mark document completed")
    )

    with pytest.raises(
        RuntimeError,
        match="Could not mark document completed",
    ):
        await service.ingest_document(
            document_id=document_id,
            user_id=user_id,
        )

    updated_document = await DocumentRepository(session).get_by_id(
        document_id
    )

    assert updated_document.status == DocumentStatus.FAILED

    saved_chunks = await service.chunk_repository.get_by_document_id(
        document_id
    )

    assert saved_chunks == []

    service.vector_store_service.delete_document_vectors.assert_called_once_with(
        document_id=str(document_id),
        user_id=str(user_id),
    )

@pytest.mark.asyncio
async def test_ingest_document_failed_status_update_failure(session):
    user = await create_test_user(session)
    document = await DocumentRepository(session).create(
        create_test_document(user.id)
    )

    user_id = user.id
    document_id = document.id

    service = create_ingestion_service(session)

    service._extract_text = MagicMock(
        side_effect=RuntimeError("Parser failed")
    )

    service._mark_failed = AsyncMock(
        side_effect=RuntimeError("Could not persist FAILED status")
    )

    with pytest.raises(
        RuntimeError,
        match="Parser failed",
    ) as exc_info:
        await service.ingest_document(
            document_id=document_id,
            user_id=user_id,
        )

    assert any(
        "Could not persist FAILED status" in note
        for note in exc_info.value.__notes__
    )

    service.vector_store_service.delete_document_vectors.assert_not_called()

@pytest.mark.asyncio
async def test_ingest_document_rejects_wrong_owner(session):
    owner = await create_test_user(session, email="owner@example.com")
    another_user = await create_test_user(
        session,
        email="another@example.com",
    )

    document = await DocumentRepository(session).create(
        create_test_document(owner.id)
    )

    service = create_ingestion_service(session)

    with pytest.raises(DocumentNotFoundError):
        await service.ingest_document(
            document_id=document.id,
            user_id=another_user.id,
        )

    updated_document = await DocumentRepository(session).get_by_id(
        document.id
    )

    assert updated_document.status == DocumentStatus.PENDING
    service.vector_store_service.store_embeddings.assert_not_called()

@pytest.mark.asyncio
async def test_ingest_document_with_no_chunks(session):
    user = await create_test_user(session)
    document = await DocumentRepository(session).create(
        create_test_document(user.id)
    )

    user_id = user.id
    document_id = document.id

    service = create_ingestion_service(session)

    service._extract_text = MagicMock(return_value="Some extracted text")
    service._create_chunks = MagicMock(return_value=[])
    service._generate_embeddings = MagicMock(
    wraps=service._generate_embeddings
)

    with pytest.raises(ValueError):
        await service.ingest_document(
            document_id=document_id,
            user_id=user_id,
        )

    updated_document = await DocumentRepository(session).get_by_id(
        document_id
    )

    assert updated_document.status == DocumentStatus.FAILED
    service._generate_embeddings.assert_not_called()
    service.vector_store_service.store_embeddings.assert_not_called()

@pytest.mark.asyncio
async def test_ingest_document_cleanup_failure_preserves_original_error(
    session,
):
    user = await create_test_user(session)
    document = await DocumentRepository(session).create(
        create_test_document(user.id)
    )

    document_id = document.id
    user_id = user.id

    service = create_ingestion_service(session)

    service._extract_text = MagicMock(
        side_effect=RuntimeError("Original parser failure")
    )

    # Force cleanup to fail as well.
    service.vector_store_service.delete_document_vectors.side_effect = (
        RuntimeError("Qdrant cleanup failure")
    )

    # Make vector storage cleanup necessary.
    service._extract_text.side_effect = None
    service._extract_text.return_value = "Some document text"
    service._create_chunks = MagicMock(
        return_value=["First chunk"]
    )
    service._generate_embeddings = MagicMock(
        return_value=[[0.1, 0.2, 0.3]]
    )
    service._store_embeddings = MagicMock(
        return_value=["point-1"]
    )
    service._save_chunk_metadata = AsyncMock(
        side_effect=RuntimeError("Original metadata failure")
    )

    with pytest.raises(
        RuntimeError,
        match="Original metadata failure",
    ) as exc_info:
        await service.ingest_document(
            document_id=document_id,
            user_id=user_id,
        )

    assert any(
        "Qdrant cleanup failure" in note
        for note in exc_info.value.__notes__
    )

    service.vector_store_service.delete_document_vectors.assert_called_once_with(
        document_id=str(document_id),
        user_id=str(user_id),
    )


@pytest.mark.asyncio
async def test_mark_completed_document_not_found(session):
    service = create_ingestion_service(session)

    service.document_service.document_repository.update_status = AsyncMock(
        return_value=None
    )

    with pytest.raises(DocumentNotFoundError):
        await service._mark_completed(
            document_id=uuid.uuid4(),
            total_chunks=2,
        )

@pytest.mark.asyncio
async def test_mark_failed_document_not_found(session):
    service = create_ingestion_service(session)

    service.document_service.document_repository.update_status = AsyncMock(
        return_value=None
    )

    with pytest.raises(DocumentNotFoundError):
        await service._mark_failed(
            document_id=uuid.uuid4(),
        )

@pytest.mark.asyncio
async def test_ingest_document_already_processing(session):
    service = create_ingestion_service(session)

    user = await create_test_user(session)
    document = create_test_document(user.id)

    session.add(document)
    await session.commit()
    await session.refresh(document)

    # Simulate another request already processing this document.
    service.document_service.document_repository.claim_for_ingestion = AsyncMock(
        return_value=None
    )

    # Mock downstream operations to verify they are never called.
    service.parser_service.extract_text = MagicMock()
    service.embedding_service.generate_embeddings = MagicMock()

    with pytest.raises(DocumentAlreadyProcessingError):
        await service.ingest_document(
            document_id=document.id,
            user_id=user.id,
        )

    # Verify that ingestion stopped before parsing or storing vectors.
    service.parser_service.extract_text.assert_not_called()
    service.embedding_service.generate_embeddings.assert_not_called()
    service.vector_store_service.store_embeddings.assert_not_called()