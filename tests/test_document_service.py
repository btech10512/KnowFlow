from knowflowai.models.user import User
from knowflowai.models.document import DocumentStatus
import pytest
import pytest_asyncio
import uuid

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from sqlmodel import SQLModel, StaticPool

from knowflowai.models.user import User
from knowflowai.models.document import DocumentStatus
from knowflowai.repositories.document_repository import DocumentRepository
from knowflowai.services.document_service import DocumentService
from knowflowai.exceptions.document_exceptions import DocumentNotFoundError, DocumentAlreadyExistsError

from io import BytesIO
from pathlib import Path

from fastapi import UploadFile

from knowflowai.repositories.document_repository import DocumentRepository
from knowflowai.services.file_service import FileService
from knowflowai.services.document_service import DocumentService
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
def document_service(session):
    repository = DocumentRepository(session)
    return DocumentService(repository)


@pytest.mark.asyncio
async def test_create_document_success(document_service):
    user = User(
        full_name="Test User",
        email="test@example.com",
        hashed_password="hashed_password"
    )

    # Persist a user first so the document's foreign key is valid.
    # Use the test session to add and commit this user.

    document = await document_service.create_document(
        user_id=user.id,
        filename="machine_learning.pdf",
        file_path="data/uploads/machine_learning.pdf",
        file_hash="abc123"
    )

    assert document.filename == "machine_learning.pdf"
    assert document.user_id == user.id
    assert document.status == DocumentStatus.PENDING




@pytest.mark.asyncio
async def test_create_documents_have_unique_ids(document_service, session):

    user = User(
        full_name="Test User",
        email="unique@example.com",
        hashed_password="hashed_password"
    )

    session.add(user)
    await session.commit()
    await session.refresh(user)

    document1 = await document_service.create_document(
        user_id=user.id,
        filename="document1.pdf",
        file_path="data/uploads/document1.pdf",
        file_hash="hash1"
    )

    document2 = await document_service.create_document(
        user_id=user.id,
        filename="document2.pdf",
        file_path="data/uploads/document2.pdf",
        file_hash="hash2"
    )

    assert document1.id != document2.id


@pytest.mark.asyncio
async def test_create_document_preserves_file_hash(document_service, session):

    user = User(
        full_name="Test User",
        email="hash@example.com",
        hashed_password="hashed_password"
    )

    session.add(user)
    await session.commit()
    await session.refresh(user)

    document = await document_service.create_document(
        user_id=user.id,
        filename="machine_learning.pdf",
        file_path="data/uploads/machine_learning.pdf",
        file_hash="sha256_abc123"
    )

    assert document.file_hash == "sha256_abc123"


@pytest.mark.asyncio
async def test_get_document_by_id_success(document_service, session):

    user = User(
        full_name="Test User",
        email="getdoc@example.com",
        hashed_password="hashed_password"
    )

    session.add(user)
    await session.commit()
    await session.refresh(user)

    created_document = await document_service.create_document(
        user_id=user.id,
        filename="test.pdf",
        file_path="data/uploads/test.pdf",
        file_hash="hash123"
    )

    document = await document_service.get_document_by_id(
        document_id=created_document.id,
        user_id=user.id
    )

    assert document.id == created_document.id
    assert document.user_id == user.id
    assert document.filename == "test.pdf"


@pytest.mark.asyncio
async def test_get_document_by_id_wrong_user(document_service, session):

    user_a = User(
        full_name="User A",
        email="usera@example.com",
        hashed_password="hashed_password"
    )

    user_b = User(
        full_name="User B",
        email="userb@example.com",
        hashed_password="hashed_password"
    )

    session.add(user_a)
    session.add(user_b)
    await session.commit()
    await session.refresh(user_a)
    await session.refresh(user_b)

    created_document = await document_service.create_document(
        user_id=user_a.id,
        filename="private.pdf",
        file_path="data/uploads/private.pdf",
        file_hash="private_hash"
    )

    with pytest.raises(DocumentNotFoundError):
        await document_service.get_document_by_id(
            document_id=created_document.id,
            user_id=user_b.id
        )

@pytest.mark.asyncio
async def test_get_user_documents_success(document_service, session):

    user = User(
        full_name="Test User",
        email="documents@example.com",
        hashed_password="hashed_password"
    )

    session.add(user)
    await session.commit()
    await session.refresh(user)

    await document_service.create_document(
        user_id=user.id,
        filename="document1.pdf",
        file_path="data/uploads/document1.pdf",
        file_hash="hash1"
    )

    await document_service.create_document(
        user_id=user.id,
        filename="document2.pdf",
        file_path="data/uploads/document2.pdf",
        file_hash="hash2"
    )

    documents = await document_service.get_user_documents(user.id)

    assert len(documents) == 2
    assert all(document.user_id == user.id for document in documents)


@pytest.mark.asyncio
async def test_get_user_documents_empty(document_service, session):

    user = User(
        full_name="Empty User",
        email="empty@example.com",
        hashed_password="hashed_password"
    )

    session.add(user)
    await session.commit()
    await session.refresh(user)

    documents = await document_service.get_user_documents(user.id)

    assert documents == []


@pytest.mark.asyncio
async def test_delete_document_success(document_service, session):

    user = User(
        full_name="Test User",
        email="delete@example.com",
        hashed_password="hashed_password"
    )

    session.add(user)
    await session.commit()
    await session.refresh(user)

    document = await document_service.create_document(
        user_id=user.id,
        filename="delete_me.pdf",
        file_path="data/uploads/delete_me.pdf",
        file_hash="delete_hash"
    )

    result = await document_service.delete_document(
        document_id=document.id,
        user_id=user.id
    )

    assert result is True

    deleted_document = await document_service.get_document_by_id(
        document_id=document.id,
        user_id=user.id
    )

    # The service should raise DocumentNotFoundError after deletion.
    with pytest.raises(DocumentNotFoundError):
        await document_service.get_document_by_id(
            document_id=document.id,
            user_id=user.id
        )

@pytest.mark.asyncio
async def test_delete_document_wrong_user(document_service, session):

    user_a = User(
        full_name="User A",
        email="deletea@example.com",
        hashed_password="hashed_password"
    )

    user_b = User(
        full_name="User B",
        email="deleteb@example.com",
        hashed_password="hashed_password"
    )

    session.add(user_a)
    session.add(user_b)
    await session.commit()
    await session.refresh(user_a)
    await session.refresh(user_b)

    document = await document_service.create_document(
        user_id=user_a.id,
        filename="private.pdf",
        file_path="data/uploads/private.pdf",
        file_hash="private_hash"
    )

    with pytest.raises(DocumentNotFoundError):
        await document_service.delete_document(
            document_id=document.id,
            user_id=user_b.id
        )

    # Verify that User A's document still exists.
    existing_document = await document_service.get_document_by_id(
        document_id=document.id,
        user_id=user_a.id
    )

    assert existing_document.id == document.id

from knowflowai.models.user import User
from knowflowai.models.document import DocumentStatus
import pytest
import pytest_asyncio

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from sqlmodel import SQLModel, StaticPool

from knowflowai.models.user import User
from knowflowai.models.document import DocumentStatus
from knowflowai.repositories.document_repository import DocumentRepository
from knowflowai.services.document_service import DocumentService
from knowflowai.exceptions.document_exceptions import DocumentNotFoundError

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
def document_service(session):
    repository = DocumentRepository(session)
    return DocumentService(repository)


@pytest.mark.asyncio
async def test_create_document_success(document_service):
    user = User(
        full_name="Test User",
        email="test@example.com",
        hashed_password="hashed_password"
    )

    # Persist a user first so the document's foreign key is valid.
    # Use the test session to add and commit this user.

    document = await document_service.create_document(
        user_id=user.id,
        filename="machine_learning.pdf",
        file_path="data/uploads/machine_learning.pdf",
        file_hash="abc123"
    )

    assert document.filename == "machine_learning.pdf"
    assert document.user_id == user.id
    assert document.status == DocumentStatus.PENDING




@pytest.mark.asyncio
async def test_create_documents_have_unique_ids(document_service, session):

    user = User(
        full_name="Test User",
        email="unique@example.com",
        hashed_password="hashed_password"
    )

    session.add(user)
    await session.commit()
    await session.refresh(user)

    document1 = await document_service.create_document(
        user_id=user.id,
        filename="document1.pdf",
        file_path="data/uploads/document1.pdf",
        file_hash="hash1"
    )

    document2 = await document_service.create_document(
        user_id=user.id,
        filename="document2.pdf",
        file_path="data/uploads/document2.pdf",
        file_hash="hash2"
    )

    assert document1.id != document2.id


@pytest.mark.asyncio
async def test_create_document_preserves_file_hash(document_service, session):

    user = User(
        full_name="Test User",
        email="hash@example.com",
        hashed_password="hashed_password"
    )

    session.add(user)
    await session.commit()
    await session.refresh(user)

    document = await document_service.create_document(
        user_id=user.id,
        filename="machine_learning.pdf",
        file_path="data/uploads/machine_learning.pdf",
        file_hash="sha256_abc123"
    )

    assert document.file_hash == "sha256_abc123"


@pytest.mark.asyncio
async def test_get_document_by_id_success(document_service, session):

    user = User(
        full_name="Test User",
        email="getdoc@example.com",
        hashed_password="hashed_password"
    )

    session.add(user)
    await session.commit()
    await session.refresh(user)

    created_document = await document_service.create_document(
        user_id=user.id,
        filename="test.pdf",
        file_path="data/uploads/test.pdf",
        file_hash="hash123"
    )

    document = await document_service.get_document_by_id(
        document_id=created_document.id,
        user_id=user.id
    )

    assert document.id == created_document.id
    assert document.user_id == user.id
    assert document.filename == "test.pdf"


@pytest.mark.asyncio
async def test_get_document_by_id_wrong_user(document_service, session):

    user_a = User(
        full_name="User A",
        email="usera@example.com",
        hashed_password="hashed_password"
    )

    user_b = User(
        full_name="User B",
        email="userb@example.com",
        hashed_password="hashed_password"
    )

    session.add(user_a)
    session.add(user_b)
    await session.commit()
    await session.refresh(user_a)
    await session.refresh(user_b)

    created_document = await document_service.create_document(
        user_id=user_a.id,
        filename="private.pdf",
        file_path="data/uploads/private.pdf",
        file_hash="private_hash"
    )

    with pytest.raises(DocumentNotFoundError):
        await document_service.get_document_by_id(
            document_id=created_document.id,
            user_id=user_b.id
        )

@pytest.mark.asyncio
async def test_get_user_documents_success(document_service, session):

    user = User(
        full_name="Test User",
        email="documents@example.com",
        hashed_password="hashed_password"
    )

    session.add(user)
    await session.commit()
    await session.refresh(user)

    await document_service.create_document(
        user_id=user.id,
        filename="document1.pdf",
        file_path="data/uploads/document1.pdf",
        file_hash="hash1"
    )

    await document_service.create_document(
        user_id=user.id,
        filename="document2.pdf",
        file_path="data/uploads/document2.pdf",
        file_hash="hash2"
    )

    documents = await document_service.get_user_documents(user.id)

    assert len(documents) == 2
    assert all(document.user_id == user.id for document in documents)


@pytest.mark.asyncio
async def test_get_user_documents_empty(document_service, session):

    user = User(
        full_name="Empty User",
        email="empty@example.com",
        hashed_password="hashed_password"
    )

    session.add(user)
    await session.commit()
    await session.refresh(user)

    documents = await document_service.get_user_documents(user.id)

    assert documents == []




@pytest.mark.asyncio
async def test_delete_document_success(document_service, session):

    user = User(
        full_name="Test User",
        email="delete@example.com",
        hashed_password="hashed_password"
    )

    session.add(user)
    await session.commit()
    await session.refresh(user)

    document = await document_service.create_document(
        user_id=user.id,
        filename="delete_me.pdf",
        file_path="data/uploads/delete_me.pdf",
        file_hash="delete_hash"
    )

    result = await document_service.delete_document(
        document_id=document.id,
        user_id=user.id
    )

    assert result is True

    with pytest.raises(DocumentNotFoundError):
        await document_service.get_document_by_id(
            document_id=document.id,
            user_id=user.id
        )



@pytest.mark.asyncio
async def test_update_document_success(document_service, session):
    user = User(
        full_name="Update User",
        email="update@example.com",
        hashed_password="hashed_password"
    )
    session.add(user)
    await session.commit()
    await session.refresh(user)

    document = await document_service.create_document(
        user_id=user.id,
        filename="old.pdf",
        file_path="data/uploads/old.pdf",
        file_hash="update_hash"
    )

    updated_document = await document_service.update_document(
        document_id=document.id,
        user_id=user.id,
        filename="new.pdf"
    )

    assert updated_document.filename == "new.pdf"
    assert updated_document.file_path == "data/uploads/old.pdf"


@pytest.mark.asyncio
async def test_update_document_file_path(document_service, session):
    user = User(
        full_name="Path User",
        email="path@example.com",
        hashed_password="hashed_password"
    )
    session.add(user)
    await session.commit()
    await session.refresh(user)

    document = await document_service.create_document(
        user_id=user.id,
        filename="document.pdf",
        file_path="data/uploads/old.pdf",
        file_hash="path_hash"
    )

    updated_document = await document_service.update_document(
        document_id=document.id,
        user_id=user.id,
        file_path="data/uploads/new.pdf"
    )

    assert updated_document.file_path == "data/uploads/new.pdf"
    assert updated_document.filename == "document.pdf"


@pytest.mark.asyncio
async def test_update_document_wrong_user(document_service, session):
    user_a = User(
        full_name="User A",
        email="updatea@example.com",
        hashed_password="hashed_password"
    )
    user_b = User(
        full_name="User B",
        email="updateb@example.com",
        hashed_password="hashed_password"
    )

    session.add(user_a)
    session.add(user_b)
    await session.commit()
    await session.refresh(user_a)
    await session.refresh(user_b)

    document = await document_service.create_document(
        user_id=user_a.id,
        filename="private.pdf",
        file_path="data/uploads/private.pdf",
        file_hash="private_hash"
    )

    with pytest.raises(DocumentNotFoundError):
        await document_service.update_document(
            document_id=document.id,
            user_id=user_b.id,
            filename="hacked.pdf"
        )

    existing_document = await document_service.get_document_by_id(
        document_id=document.id,
        user_id=user_a.id
    )

    assert existing_document.filename == "private.pdf"



@pytest.mark.asyncio
async def test_update_document_not_found(document_service, session):
    user = User(
        full_name="Test User",
        email="notfound@example.com",
        hashed_password="hashed_password"
    )

    session.add(user)
    await session.commit()
    await session.refresh(user)

    with pytest.raises(DocumentNotFoundError):
        await document_service.update_document(
            document_id=uuid.uuid4(),
            user_id=user.id,
            filename="updated.pdf"
        )

@pytest.mark.asyncio
async def test_create_document_duplicate_hash(document_service, session):
    user = User(
        full_name="Duplicate User",
        email="duplicate@example.com",
        hashed_password="hashed_password"
    )

    session.add(user)
    await session.commit()
    await session.refresh(user)

    await document_service.create_document(
        user_id=user.id,
        filename="first.pdf",
        file_path="data/uploads/first.pdf",
        file_hash="same_hash"
    )

    with pytest.raises(DocumentAlreadyExistsError):
        await document_service.create_document(
            user_id=user.id,
            filename="second.pdf",
            file_path="data/uploads/second.pdf",
            file_hash="same_hash"
        )

@pytest.mark.asyncio
async def test_different_users_can_upload_same_file(
    document_service,
    session
):
    user_a = User(
        full_name="User A",
        email="samehash_a@example.com",
        hashed_password="hashed_password"
    )

    user_b = User(
        full_name="User B",
        email="samehash_b@example.com",
        hashed_password="hashed_password"
    )

    session.add(user_a)
    session.add(user_b)
    await session.commit()
    await session.refresh(user_a)
    await session.refresh(user_b)

    document_a = await document_service.create_document(
        user_id=user_a.id,
        filename="document.pdf",
        file_path="data/uploads/a.pdf",
        file_hash="identical_hash"
    )

    document_b = await document_service.create_document(
        user_id=user_b.id,
        filename="document.pdf",
        file_path="data/uploads/b.pdf",
        file_hash="identical_hash"
    )

    assert document_a.id != document_b.id
    assert document_a.file_hash == document_b.file_hash


@pytest.mark.asyncio
async def test_upload_document_success(session, tmp_path):
    user = User(
        full_name="Upload User",
        email="upload@example.com",
        hashed_password="hashed_password"
    )

    session.add(user)
    await session.commit()
    await session.refresh(user)

    file_service = FileService()
    file_service.upload_directory = tmp_path

    document_service = DocumentService(
        document_repository=DocumentRepository(session),
        file_service=file_service
    )

    file = UploadFile(
        filename="test.txt",
        file=BytesIO(b"KnowFlowAI test document")
    )

    document = await document_service.upload_document(
        user_id=user.id,
        file=file
    )

    assert document.filename == "test.txt"
    assert document.file_hash is not None
    assert document.status == DocumentStatus.PENDING
    assert Path(document.file_path).exists()


@pytest.mark.asyncio
async def test_upload_document_duplicate_cleanup(session, tmp_path):
    user = User(
        full_name="Duplicate Upload User",
        email="duplicate_upload@example.com",
        hashed_password="hashed_password"
    )

    session.add(user)
    await session.commit()
    await session.refresh(user)

    file_service = FileService()
    file_service.upload_directory = tmp_path

    document_service = DocumentService(
        document_repository=DocumentRepository(session),
        file_service=file_service
    )

    content = b"Same document content"

    first_file = UploadFile(
        filename="first.txt",
        file=BytesIO(content)
    )

    first_document = await document_service.upload_document(
        user_id=user.id,
        file=first_file
    )

    second_file = UploadFile(
        filename="second.txt",
        file=BytesIO(content)
    )

    with pytest.raises(DocumentAlreadyExistsError):
        await document_service.upload_document(
            user_id=user.id,
            file=second_file
        )

    # Original file should still exist
    assert Path(first_document.file_path).exists()

    # Duplicate file should have been removed
    stored_files = list(tmp_path.iterdir())
    assert len(stored_files) == 1


@pytest.mark.asyncio
async def test_create_document_success(document_service, session):
    user = User(
        full_name="Test User",
        email="test@example.com",
        hashed_password="hashed_password",
    )

    session.add(user)
    await session.commit()
    await session.refresh(user)

    document = await document_service.create_document(
        user_id=user.id,
        filename="machine_learning.pdf",
        file_path="data/uploads/machine_learning.pdf",
        file_hash="abc123",
    )

    assert document.filename == "machine_learning.pdf"
    assert document.user_id == user.id
    assert document.status == DocumentStatus.PENDING