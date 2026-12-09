
import uuid

import pytest
import pytest_asyncio

from httpx import AsyncClient, ASGITransport
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from sqlmodel import SQLModel, StaticPool

from knowflowai.main import app
from knowflowai.db.database import get_session
from knowflowai.api.routes.document import get_document_service
from knowflowai.services.document_service import DocumentService
from knowflowai.services.file_service import FileService
from knowflowai.repositories.document_repository import DocumentRepository
# Ensure models are registered with SQLModel metadata.
from knowflowai.models.user import User
from knowflowai.models.document import Document
from knowflowai.api.routes.document import get_document_ingestion_service
from knowflowai.exceptions.document_exceptions import (
    DocumentAlreadyProcessingError,
)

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


@pytest_asyncio.fixture
async def client(session, tmp_path):

    async def override_get_session():
        yield session

    def override_get_document_service():
        file_service = FileService()
        file_service.upload_directory = tmp_path

        return DocumentService(
            document_repository=DocumentRepository(session),
            file_service=file_service,
        )

    app.dependency_overrides[get_session] = override_get_session
    app.dependency_overrides[
        get_document_service
    ] = override_get_document_service

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as test_client:
        yield test_client

    app.dependency_overrides.clear()


async def authenticate_user(client):
    await client.post(
        "/auth/register",
        json={
            "full_name": "Document API User",
            "email": "document_api@example.com",
            "password": "password123",
        },
    )

    login_response = await client.post(
        "/auth/login",
        json={
            "email": "document_api@example.com",
            "password": "password123",
        },
    )

    return {
        "Authorization": (
            f"Bearer {login_response.json()['access_token']}"
        )
    }


@pytest.mark.asyncio
async def test_get_nonexistent_document_returns_404(client):
    headers = await authenticate_user(client)

    response = await client.get(
        f"/documents/{uuid.uuid4()}",
        headers=headers,
    )

    assert response.status_code == 404

    data = response.json()

    assert data["error"]["code"] == "DOCUMENT_NOT_FOUND"


@pytest.mark.asyncio
async def test_duplicate_document_upload_returns_409(client):
    headers = await authenticate_user(client)

    content = b"KnowFlowAI duplicate upload test"

    first_response = await client.post(
        "/documents/upload",
        headers=headers,
        files={
            "file": ("first.txt", content, "text/plain")
        },
    )

    assert first_response.status_code == 201

    second_response = await client.post(
        "/documents/upload",
        headers=headers,
        files={
            "file": ("second.txt", content, "text/plain")
        },
    )

    assert second_response.status_code == 409

    data = second_response.json()

    assert data["error"]["code"] == "DOCUMENT_ALREADY_EXISTS"


@pytest.mark.asyncio
async def test_unsupported_file_upload_returns_400(client):
    headers = await authenticate_user(client)

    response = await client.post(
        "/documents/upload",
        headers=headers,
        files={
            "file": (
                "malware.exe",
                b"invalid file",
                "application/octet-stream",
            )
        },
    )

    assert response.status_code == 400

    data = response.json()

    assert data["error"]["code"] == "FILE_VALIDATION_ERROR"


@pytest.mark.asyncio
async def test_ingest_already_processing_returns_409(client):
    headers = await authenticate_user(client)

    class FakeIngestionService:
        async def ingest_document(self, document_id, user_id):
            raise DocumentAlreadyProcessingError()

    app.dependency_overrides[get_document_ingestion_service] = (
        lambda: FakeIngestionService()
    )

    response = await client.post(
        f"/documents/{uuid.uuid4()}/ingest",
        headers=headers,
    )

    assert response.status_code == 409

    data = response.json()

    assert data["error"]["code"] == "DOCUMENT_ALREADY_PROCESSING"