import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, File, UploadFile, status

from knowflowai.api.deps import CurrentUser, SessionDep
from knowflowai.models.user import User
from knowflowai.repositories.document_repository import DocumentRepository
from knowflowai.services.document_service import DocumentService

from fastapi import Request

from knowflowai.repositories.document_chunk_repository import DocumentChunkRepository
from knowflowai.services.document_ingestion_service import DocumentIngestionService
from knowflowai.services.document_parser_service import DocumentParserService
from knowflowai.services.chunking_service import ChunkingService
router = APIRouter(
    prefix="/documents",
    tags=["Documents"]
)


def get_document_service(
    session: SessionDep
) -> DocumentService:
    return DocumentService(
        document_repository=DocumentRepository(session)
    )


DocumentServiceDep = Annotated[
    DocumentService,
    Depends(get_document_service)
]
def get_document_ingestion_service(
    session: SessionDep,
    request: Request,
) -> DocumentIngestionService:

    document_service = DocumentService(
        document_repository=DocumentRepository(session)
    )

    return DocumentIngestionService(
        document_service=document_service,
        parser_service=DocumentParserService(),
        chunking_service=ChunkingService(),
        embedding_service=request.app.state.embedding_service,
        vector_store_service=request.app.state.vector_store_service,
        chunk_repository=DocumentChunkRepository(session),
    )


DocumentIngestionServiceDep = Annotated[
    DocumentIngestionService,
    Depends(get_document_ingestion_service),
]

@router.post(
    "/upload",
    status_code=status.HTTP_201_CREATED
)
async def upload_document(
    current_user: CurrentUser,
    document_service: DocumentServiceDep,
    file: UploadFile = File(...)
):
    document = await document_service.upload_document(
        user_id=current_user.id,
        file=file
    )

    return {
        "id": document.id,
        "filename": document.filename,
        "file_hash": document.file_hash,
        "status": document.status,
        "created_at": document.created_at
    }
@router.get("/")
async def get_user_documents(
    current_user: CurrentUser,
    document_service: DocumentServiceDep
):
    documents = await document_service.get_user_documents(
        user_id=current_user.id
    )

    return documents

@router.get("/{document_id}")
async def get_document(
    document_id: uuid.UUID,
    current_user: CurrentUser,
    document_service: DocumentServiceDep
):
    document = await document_service.get_document_by_id(
        document_id=document_id,
        user_id=current_user.id
    )

    return document

@router.delete("/{document_id}")
async def delete_document(
    document_id: uuid.UUID,
    current_user: CurrentUser,
    document_service: DocumentServiceDep
):
    await document_service.delete_document(
        document_id=document_id,
        user_id=current_user.id
    )

    return {"message": "Document deleted successfully"}


@router.post("/{document_id}/ingest")
async def ingest_document(
    document_id: uuid.UUID,
    current_user: CurrentUser,
    ingestion_service: DocumentIngestionServiceDep,
):
    document = await ingestion_service.ingest_document(
        document_id=document_id,
        user_id=current_user.id,
    )

    return {
        "id": document.id,
        "filename": document.filename,
        "status": document.status,
        "total_chunks": document.total_chunks,
    }
