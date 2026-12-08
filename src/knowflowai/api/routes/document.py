import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, File, UploadFile, status

from knowflowai.api.deps import CurrentUser, SessionDep
from knowflowai.models.user import User
from knowflowai.repositories.document_repository import DocumentRepository
from knowflowai.services.document_service import DocumentService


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

