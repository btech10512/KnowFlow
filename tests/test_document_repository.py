import uuid
import pytest

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from knowflowai.models.document import Document, DocumentStatus
from knowflowai.models.user import User
from knowflowai.repositories.document_repository import DocumentRepository
from knowflowai.repositories.user_repository import UserRepository
import pytest_asyncio
from sqlmodel import SQLModel, StaticPool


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
async def create_test_user(session, email: str = "owner@example.com") -> User:
    user_repo = UserRepository(session)

    user = User(
        full_name="Document Owner",
        email=email,
        hashed_password="hashed_password",
    )

    return await user_repo.create(user)


def create_test_document(user_id: uuid.UUID, filename: str = "project-plan.pdf") -> Document:
    return Document(
        filename=filename,
        file_path=f"data/uploads/{filename}",
        file_hash=f"hash-{filename}",
        user_id=user_id,
    )


# --- create() ---

@pytest.mark.asyncio
async def test_create_document(session):
    user = await create_test_user(session)
    repo = DocumentRepository(session)

    doc = create_test_document(user.id)

    created_doc = await repo.create(doc)

    assert created_doc.id is not None
    assert isinstance(created_doc.id, uuid.UUID)
    assert created_doc.filename == "project-plan.pdf"
    assert created_doc.user_id == user.id

    persisted_doc = await repo.get_by_id(created_doc.id)

    assert persisted_doc is not None
    assert persisted_doc.filename == "project-plan.pdf"


# --- get_by_id() ---

@pytest.mark.asyncio
async def test_get_by_id_found(session):
    user = await create_test_user(session)
    repo = DocumentRepository(session)

    saved_doc = await repo.create(create_test_document(user.id))

    retrieved_doc = await repo.get_by_id(saved_doc.id)

    assert retrieved_doc is not None
    assert retrieved_doc.id == saved_doc.id
    assert retrieved_doc.filename == "project-plan.pdf"


@pytest.mark.asyncio
async def test_get_by_id_not_found(session):
    repo = DocumentRepository(session)

    retrieved_doc = await repo.get_by_id(uuid.uuid4())

    assert retrieved_doc is None


# --- get_by_user_id() ---

@pytest.mark.asyncio
async def test_get_by_user_id_found(session):
    user1 = await create_test_user(session, email="user1@example.com")
    user2 = await create_test_user(session, email="user2@example.com")
    repo = DocumentRepository(session)

    doc1 = await repo.create(create_test_document(user1.id, "doc1.pdf"))
    doc2 = await repo.create(create_test_document(user1.id, "doc2.pdf"))

    await repo.create(create_test_document(user2.id, "other-user.pdf"))

    user1_docs = await repo.get_by_user_id(user1.id)

    assert len(user1_docs) == 2
    assert {doc.id for doc in user1_docs} == {doc1.id, doc2.id}


@pytest.mark.asyncio
async def test_get_by_user_id_empty(session):
    repo = DocumentRepository(session)

    docs = await repo.get_by_user_id(uuid.uuid4())

    assert docs == []


# --- get_all() ---

@pytest.mark.asyncio
async def test_get_all(session):
    user = await create_test_user(session)
    repo = DocumentRepository(session)

    doc1 = await repo.create(create_test_document(user.id, "doc1.pdf"))
    doc2 = await repo.create(create_test_document(user.id, "doc2.pdf"))
    doc3 = await repo.create(create_test_document(user.id, "doc3.pdf"))

    all_docs = await repo.get_all()

    assert len(all_docs) == 3
    assert {doc.id for doc in all_docs} == {
        doc1.id,
        doc2.id,
        doc3.id,
    }


@pytest.mark.asyncio
async def test_get_all_empty(session):
    repo = DocumentRepository(session)

    docs = await repo.get_all()

    assert docs == []


# --- update() ---

@pytest.mark.asyncio
async def test_update_document(session):
    user = await create_test_user(session)
    repo = DocumentRepository(session)

    saved_doc = await repo.create(
        create_test_document(user.id, "old-name.pdf")
    )

    # Create a separate object with the same ID and updated fields
    updated_document = Document(
        id=saved_doc.id,
        user_id=user.id,
        filename="new-name.pdf",
        file_path="data/uploads/new-name.pdf",
        file_hash="updated-hash",
    )

    updated_doc = await repo.update(updated_document)

    assert updated_doc is not None
    assert updated_doc.id == saved_doc.id
    assert updated_doc.filename == "new-name.pdf"
    assert updated_doc.file_path == "data/uploads/new-name.pdf"
    assert updated_doc.file_hash == "updated-hash"

    retrieved_doc = await repo.get_by_id(saved_doc.id)

    assert retrieved_doc is not None
    assert retrieved_doc.filename == "new-name.pdf"


@pytest.mark.asyncio
async def test_update_nonexistent_document(session):
    repo = DocumentRepository(session)

    nonexistent_doc = Document(
        id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        filename="ghost.pdf",
        file_path="data/uploads/ghost.pdf",
        file_hash="ghost-hash",
    )

    result = await repo.update(nonexistent_doc)

    assert result is None


# --- delete() ---

@pytest.mark.asyncio
async def test_delete_existing_document(session):
    user = await create_test_user(session)
    repo = DocumentRepository(session)

    saved_doc = await repo.create(
        create_test_document(user.id, "to-delete.pdf")
    )

    result = await repo.delete(saved_doc.id)

    assert result is True

    deleted_doc = await repo.get_by_id(saved_doc.id)

    assert deleted_doc is None


@pytest.mark.asyncio
async def test_delete_nonexistent_document(session):
    repo = DocumentRepository(session)

    result = await repo.delete(uuid.uuid4())

    assert result is False


@pytest.mark.asyncio
async def test_update_status(session):
    user = await create_test_user(session)
    repo = DocumentRepository(session)

    document = await repo.create(create_test_document(user.id))

    updated = await repo.update_status(
        document.id,
        DocumentStatus.PROCESSING,
    )

    assert updated is not None
    assert updated.status == DocumentStatus.PROCESSING


@pytest.mark.asyncio
async def test_update_status_with_total_chunks(session):
    user = await create_test_user(session)
    repo = DocumentRepository(session)

    document = await repo.create(create_test_document(user.id))

    updated = await repo.update_status(
        document.id,
        DocumentStatus.COMPLETED,
        total_chunks=10,
    )

    assert updated is not None
    assert updated.status == DocumentStatus.COMPLETED
    assert updated.total_chunks == 10
@pytest.mark.asyncio
async def test_claim_for_ingestion_success(session):
    user = await create_test_user(session)
    repo = DocumentRepository(session)

    document = await repo.create(create_test_document(user.id))

    claimed = await repo.claim_for_ingestion(document.id)

    assert claimed is not None
    assert claimed.id == document.id
    assert claimed.status == DocumentStatus.PROCESSING

@pytest.mark.asyncio
async def test_claim_for_ingestion_already_processing(session):
    user = await create_test_user(session)
    repo = DocumentRepository(session)

    document = await repo.create(create_test_document(user.id))

    await repo.update_status(
        document.id,
        DocumentStatus.PROCESSING,
    )
    await session.commit()

    claimed = await repo.claim_for_ingestion(document.id)

    assert claimed is None

@pytest.mark.asyncio
async def test_claim_for_ingestion_document_not_found(session):
    repo = DocumentRepository(session)

    claimed = await repo.claim_for_ingestion(uuid.uuid4())

    assert claimed is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status",
    [
        DocumentStatus.COMPLETED,
        DocumentStatus.FAILED,
    ],
)
async def test_claim_for_ingestion_rejects_terminal_statuses(
    session,
    status,
):
    user = await create_test_user(session)
    repo = DocumentRepository(session)

    document = await repo.create(create_test_document(user.id))

    await repo.update_status(
        document.id,
        status,
    )
    await session.commit()

    claimed = await repo.claim_for_ingestion(document.id)

    assert claimed is None

    persisted_document = await repo.get_by_id(document.id)
    assert persisted_document.status == status




# import uuid
# import pytest
# from knowflowai.models.document import Document  # Adjust import paths to match your project
# from knowflowai.models.user import User
# from knowflowai.repositories.document_repository import DocumentRepository
# from knowflowai.repositories.user_repository import UserRepository


# # Helper to create a valid parent user for foreign-key constraints
# async def create_test_user(session, email: str = "owner@example.com") -> User:
#     user_repo = UserRepository(session)
#     user = User(
#         full_name="Document Owner",
#         email=email,
#         hashed_password="hashed_password",
#     )
#     return await user_repo.create(user)


# # --- create() ---
# @pytest.mark.asyncio
# async def test_create_document(session):
#     user = await create_test_user(session)
#     repo = DocumentRepository(session)

#     doc = Document(
#         title="Project Plan",
#         content="Initial draft content",
#         user_id=user.id,
#     )

#     created_doc = await repo.create(doc)

#     assert created_doc.id is not None
#     assert isinstance(created_doc.id, uuid.UUID)
#     assert created_doc.title == "Project Plan"
#     assert created_doc.content == "Initial draft content"
#     assert created_doc.user_id == user.id

#     persisted_doc = await repo.get_by_id(created_doc.id)
#     assert persisted_doc is not None
#     assert persisted_doc.title == "Project Plan"


# # --- get_by_id() ---
# @pytest.mark.asyncio
# async def test_get_by_id_found(session):
#     user = await create_test_user(session)
#     repo = DocumentRepository(session)

#     doc = Document(title="Specs", content="System specs", user_id=user.id)
#     saved_doc = await repo.create(doc)

#     retrieved_doc = await repo.get_by_id(saved_doc.id)

#     assert retrieved_doc is not None
#     assert retrieved_doc.id == saved_doc.id
#     assert retrieved_doc.title == "Specs"


# @pytest.mark.asyncio
# async def test_get_by_id_not_found(session):
#     repo = DocumentRepository(session)

#     random_id = uuid.uuid4()
#     retrieved_doc = await repo.get_by_id(random_id)

#     assert retrieved_doc is None


# # --- get_by_user_id() ---
# @pytest.mark.asyncio
# async def test_get_by_user_id_found(session):
#     user1 = await create_test_user(session, email="user1@example.com")
#     user2 = await create_test_user(session, email="user2@example.com")
#     repo = DocumentRepository(session)

#     doc1 = await repo.create(Document(title="Doc 1", content="A", user_id=user1.id))
#     doc2 = await repo.create(Document(title="Doc 2", content="B", user_id=user1.id))
#     await repo.create(Document(title="Other User Doc", content="C", user_id=user2.id))

#     user1_docs = await repo.get_by_user_id(user1.id)

#     assert len(user1_docs) == 2
#     assert {d.id for d in user1_docs} == {doc1.id, doc2.id}


# @pytest.mark.asyncio
# async def test_get_by_user_id_empty(session):
#     repo = DocumentRepository(session)

#     docs = await repo.get_by_user_id(uuid.uuid4())

#     assert docs == []


# # --- get_all() ---
# @pytest.mark.asyncio
# async def test_get_all(session):
#     user = await create_test_user(session)
#     repo = DocumentRepository(session)

#     doc1 = await repo.create(Document(title="Doc 1", content="1", user_id=user.id))
#     doc2 = await repo.create(Document(title="Doc 2", content="2", user_id=user.id))
#     doc3 = await repo.create(Document(title="Doc 3", content="3", user_id=user.id))

#     all_docs = await repo.get_all()

#     assert len(all_docs) == 3
#     assert {d.id for d in all_docs} == {doc1.id, doc2.id, doc3.id}


# # --- update() ---
# @pytest.mark.asyncio
# async def test_update_document(session):
#     user = await create_test_user(session)
#     repo = DocumentRepository(session)

#     doc = Document(title="Old Title", content="Old Content", user_id=user.id)
#     saved_doc = await repo.create(doc)

#     saved_doc.title = "New Title"
#     saved_doc.content = "New Content"

#     updated_doc = await repo.update(saved_doc)

#     assert updated_doc is not None
#     assert updated_doc.id == saved_doc.id
#     assert updated_doc.title == "New Title"
#     assert updated_doc.content == "New Content"

#     retrieved_doc = await repo.get_by_id(saved_doc.id)
#     assert retrieved_doc is not None
#     assert retrieved_doc.title == "New Title"
#     assert retrieved_doc.content == "New Content"


# @pytest.mark.asyncio
# async def test_update_nonexistent_document(session):
#     repo = DocumentRepository(session)

#     nonexistent_doc = Document(
#         id=uuid.uuid4(),
#         title="Ghost Doc",
#         content="No content",
#         user_id=uuid.uuid4(),
#     )

#     result = await repo.update(nonexistent_doc)

#     assert result is None


# # --- delete() ---
# @pytest.mark.asyncio
# async def test_delete_existing_document(session):
#     user = await create_test_user(session)
#     repo = DocumentRepository(session)

#     doc = Document(title="To Delete", content="Temp", user_id=user.id)
#     saved_doc = await repo.create(doc)

#     result = await repo.delete(saved_doc.id)
#     assert result is True

#     deleted_doc = await repo.get_by_id(saved_doc.id)
#     assert deleted_doc is None


# @pytest.mark.asyncio
# async def test_delete_nonexistent_document(session):
#     repo = DocumentRepository(session)

#     result = await repo.delete(uuid.uuid4())

#     assert result is False



