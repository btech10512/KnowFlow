
import uuid
import pytest
import pytest_asyncio

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel

from knowflowai.models.user import User
from knowflowai.models.document import Document, DocumentChunk

from knowflowai.repositories.user_repository import UserRepository
from knowflowai.repositories.document_repository import DocumentRepository
from knowflowai.repositories.document_chunk_repository import (
    DocumentChunkRepository,
)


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
    user_repo = UserRepository(session)

    user = User(
        full_name="Document Owner",
        email=email,
        hashed_password="hashed_password",
    )

    return await user_repo.create(user)


def create_test_document(user_id: uuid.UUID, filename="project-plan.pdf"):
    return Document(
        filename=filename,
        file_path=f"data/uploads/{filename}",
        file_hash=f"hash-{filename}",
        user_id=user_id,
    )


@pytest.mark.asyncio
async def test_create_many_chunks(session):
    user = await create_test_user(session)
    document = await DocumentRepository(session).create(
        create_test_document(user.id)
    )

    repo = DocumentChunkRepository(session)

    chunks = [
        DocumentChunk(
            document_id=document.id,
            chunk_index=0,
            content_hash="hash-0",
        ),
        DocumentChunk(
            document_id=document.id,
            chunk_index=1,
            content_hash="hash-1",
        ),
    ]

    result = await repo.create_many(chunks)

    assert len(result) == 2
    assert result[0].chunk_index == 0
    assert result[1].chunk_index == 1


@pytest.mark.asyncio
async def test_create_many_empty_list(session):
    repo = DocumentChunkRepository(session)

    result = await repo.create_many([])

    assert result == []


@pytest.mark.asyncio
async def test_get_chunks_by_document_id(session):
    user = await create_test_user(session)
    document = await DocumentRepository(session).create(
        create_test_document(user.id)
    )

    repo = DocumentChunkRepository(session)

    chunks = [
        DocumentChunk(
            document_id=document.id,
            chunk_index=1,
            content_hash="hash-1",
        ),
        DocumentChunk(
            document_id=document.id,
            chunk_index=0,
            content_hash="hash-0",
        ),
    ]

    await repo.create_many(chunks)
    await session.commit()

    result = await repo.get_by_document_id(document.id)

    assert len(result) == 2
    assert [chunk.chunk_index for chunk in result] == [0, 1]


@pytest.mark.asyncio
async def test_delete_chunks_by_document_id(session):
    user = await create_test_user(session)
    document = await DocumentRepository(session).create(
        create_test_document(user.id)
    )

    repo = DocumentChunkRepository(session)

    chunks = [
        DocumentChunk(
            document_id=document.id,
            chunk_index=i,
            content_hash=f"hash-{i}",
        )
        for i in range(3)
    ]

    await repo.create_many(chunks)
    await session.commit()

    deleted_count = await repo.delete_by_document_id(document.id)

    assert deleted_count == 3

    remaining = await repo.get_by_document_id(document.id)

    assert remaining == []


@pytest.mark.asyncio
async def test_delete_does_not_affect_other_documents(session):
    user = await create_test_user(session)

    document1 = await DocumentRepository(session).create(
        create_test_document(user.id, "document1.pdf")
    )

    document2 = await DocumentRepository(session).create(
        create_test_document(user.id, "document2.pdf")
    )

    repo = DocumentChunkRepository(session)

    await repo.create_many([
        DocumentChunk(
            document_id=document1.id,
            chunk_index=0,
            content_hash="hash-1",
        ),
        DocumentChunk(
            document_id=document2.id,
            chunk_index=0,
            content_hash="hash-2",
        ),
    ])
    await session.commit()

    await repo.delete_by_document_id(document1.id)

    remaining = await repo.get_by_document_id(document2.id)

    assert len(remaining) == 1
    assert remaining[0].document_id == document2.id
