
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from knowflowai.exceptions.conversation_exceptions import (
    ConversationNotFoundError,
)
from knowflowai.exceptions.vector_store_exceptions import VectorStoreError
from knowflowai.exceptions.user_exceptions import (
    UserAlreadyExistsError,
    UserNotFoundError,
    InvalidCredentialsError,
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
from knowflowai.exceptions.document_exceptions import (
    DocumentAlreadyExistsError,
    DocumentNotFoundError,
    DocumentAlreadyProcessingError
)


EXCEPTION_STATUS_MAP = {
    UserAlreadyExistsError: (409, "USER_ALREADY_EXISTS"),
    UserNotFoundError: (404, "USER_NOT_FOUND"),
    InvalidCredentialsError: (401, "INVALID_CREDENTIALS"),
    DocumentAlreadyExistsError: (409, "DOCUMENT_ALREADY_EXISTS"),
    DocumentNotFoundError: (404, "DOCUMENT_NOT_FOUND"),
    FileValidationError: (400, "FILE_VALIDATION_ERROR"),
    FileStorageError: (500, "FILE_STORAGE_ERROR"),
    UnsupportedDocumentFormatError: (415, "UNSUPPORTED_DOCUMENT_FORMAT"),
    EmptyDocumentError: (422, "EMPTY_DOCUMENT"),
    DocumentParsingError: (422, "DOCUMENT_PARSING_ERROR"),
    ConversationNotFoundError: (404, "CONVERSATION_NOT_FOUND"),
    DocumentAlreadyProcessingError: (409, "DOCUMENT_ALREADY_PROCESSING"),
    VectorStoreError: (503, "VECTOR_STORE_UNAVAILABLE"),
}


async def domain_exception_handler(
    request: Request,
    exc: Exception,
):
    exception_class = next(
        (
            cls
            for cls in type(exc).__mro__
            if cls in EXCEPTION_STATUS_MAP
        ),
        None,
    )

    if exception_class is None:
        return await unexpected_exception_handler(request, exc)

    status_code, error_code = EXCEPTION_STATUS_MAP[exception_class]

    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": error_code,
                "message": str(exc) or error_code.replace("_", " ").title(),
            }
        },
    )

async def unexpected_exception_handler(
    request: Request,
    exc: Exception,
):
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "code": "INTERNAL_SERVER_ERROR",
                "message": "An unexpected error occurred.",
            }
        },
    )


def register_exception_handlers(app: FastAPI):
    for exception_class in EXCEPTION_STATUS_MAP:
        app.add_exception_handler(
            exception_class,
            domain_exception_handler,
        )

    app.add_exception_handler(
        Exception,
        unexpected_exception_handler,
    )
