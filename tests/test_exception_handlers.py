
import pytest
import pytest_asyncio

from fastapi import FastAPI
from httpx import AsyncClient, ASGITransport

from knowflowai.api.exception_handlers import register_exception_handlers

from knowflowai.exceptions.conversation_exceptions import (
    ConversationNotFoundError,
)
from knowflowai.exceptions.document_exceptions import (
    DocumentAlreadyProcessingError,
)
from knowflowai.exceptions.vector_store_exceptions import (
    VectorStoreError,
)

from knowflowai.exceptions.user_exceptions import (
    UserAlreadyExistsError,
    UserNotFoundError,
    InvalidCredentialsError,
)
from knowflowai.exceptions.document_exceptions import (
    DocumentAlreadyExistsError,
    DocumentNotFoundError,
)
from knowflowai.exceptions.file_exceptions import (
    FileValidationError,
    FileStorageError,
)
from knowflowai.exceptions.parser_exceptions import (
    DocumentParsingError,
    UnsupportedDocumentFormatError,
    EmptyDocumentError,
)


@pytest.fixture
def app():
    test_app = FastAPI()
    register_exception_handlers(test_app)
    return test_app


@pytest_asyncio.fixture
async def client(app):
    async with AsyncClient(
        transport=ASGITransport(
            app=app,
            raise_app_exceptions=False,
        ),
        base_url="http://test",
    ) as test_client:
        yield test_client


@pytest.mark.parametrize(
    ("exception_class", "expected_status", "expected_code"),
        [
        (UserAlreadyExistsError, 409, "USER_ALREADY_EXISTS"),
        (UserNotFoundError, 404, "USER_NOT_FOUND"),
        (InvalidCredentialsError, 401, "INVALID_CREDENTIALS"),
        (DocumentAlreadyExistsError, 409, "DOCUMENT_ALREADY_EXISTS"),
        (DocumentNotFoundError, 404, "DOCUMENT_NOT_FOUND"),
        (FileValidationError, 400, "FILE_VALIDATION_ERROR"),
        (FileStorageError, 500, "FILE_STORAGE_ERROR"),
        (UnsupportedDocumentFormatError, 415, "UNSUPPORTED_DOCUMENT_FORMAT"),
        (EmptyDocumentError, 422, "EMPTY_DOCUMENT"),
        (DocumentParsingError, 422, "DOCUMENT_PARSING_ERROR"),
        (ConversationNotFoundError, 404, "CONVERSATION_NOT_FOUND"),
        (DocumentAlreadyProcessingError, 409, "DOCUMENT_ALREADY_PROCESSING"),
        (VectorStoreError, 503, "VECTOR_STORE_UNAVAILABLE"),
    ],
)
@pytest.mark.asyncio
async def test_domain_exception_returns_correct_response(
    app,
    client,
    exception_class,
    expected_status,
    expected_code,
):
    async def raise_exception():
        raise exception_class("Test error")

    app.add_api_route("/test", raise_exception)

    response = await client.get("/test")

    assert response.status_code == expected_status

    data = response.json()

    assert data["error"]["code"] == expected_code
    assert data["error"]["message"] == "Test error"


@pytest.mark.asyncio
async def test_unexpected_exception_returns_safe_response(
    app,
    client,
):
    async def raise_exception():
        raise RuntimeError("Sensitive internal information")

    app.add_api_route("/test", raise_exception)

    response = await client.get("/test")

    assert response.status_code == 500

    data = response.json()

    assert data["error"]["code"] == "INTERNAL_SERVER_ERROR"
    assert data["error"]["message"] == (
        "An unexpected error occurred."
    )
    assert "Sensitive internal information" not in response.text



@pytest.mark.asyncio
async def test_domain_exception_handler_supports_subclasses(app, client):
    class CustomDocumentParsingError(DocumentParsingError):
        pass

    async def raise_exception():
        raise CustomDocumentParsingError("Custom parsing failure")

    app.add_api_route("/test-subclass", raise_exception)

    response = await client.get("/test-subclass")

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "DOCUMENT_PARSING_ERROR"
    assert response.json()["error"]["message"] == "Custom parsing failure"
