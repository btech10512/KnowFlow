
import uuid

from knowflowai.models.document import Document, DocumentStatus
from knowflowai.repositories.document_repository import DocumentRepository
from knowflowai.exceptions.document_exceptions import DocumentNotFoundError,DocumentAlreadyExistsError

from fastapi import UploadFile

from knowflowai.services.file_service import FileService

class DocumentService:

    def __init__(self, document_repository: DocumentRepository, file_service: FileService | None = None):
        self.document_repository = document_repository
        self.file_service = file_service or FileService()

    async def create_document(
            self,
            user_id: uuid.UUID,
            filename: str,
            file_path: str,
            file_hash: str,
    ) -> Document:
        document = Document(
            user_id=user_id,
            filename=filename,
            file_path=file_path,
            file_hash=file_hash,
            status=DocumentStatus.PENDING
        )
        created_document = await self.document_repository.create(document)

        return created_document


    async def get_document_by_id(
        self,
        document_id: uuid.UUID,
        user_id: uuid.UUID
    ) -> Document:

        document = await self.document_repository.get_by_id(document_id)

        if not document or document.user_id != user_id:
            raise DocumentNotFoundError()

        return document


    async def get_user_documents(
    self,
    user_id: uuid.UUID
) -> list[Document]:

        documents = await self.document_repository.get_by_user_id(user_id)

        return documents

    async def delete_document(
    self,
    document_id: uuid.UUID,
    user_id: uuid.UUID
) -> bool:

        document = await self.get_document_by_id(
            document_id=document_id,
            user_id=user_id
        )
        self.file_service.delete_file(document.file_path)
        return await self.document_repository.delete(document.id)
    
    async def update_document(
    self,
    document_id: uuid.UUID,
    user_id: uuid.UUID,
    filename: str | None = None,
    file_path: str | None = None,
) -> Document:

    # 1. Retrieve the document and verify ownership
        document = await self.get_document_by_id(
            document_id=document_id,
            user_id=user_id
        )

        # 2. Update only the fields provided
        if filename is not None:
            document.filename = filename

        if file_path is not None:
            document.file_path = file_path

        # 3. Persist the changes
        updated_document = await self.document_repository.update(document)

        return updated_document

    async def create_document(
    self,
    user_id: uuid.UUID,
    filename: str,
    file_path: str,
    file_hash: str,
) -> Document:

    # 1. Check whether this user already uploaded identical content
        existing_document = await self.document_repository.get_by_file_hash(
            user_id=user_id,
            file_hash=file_hash
        )

        if existing_document:
            raise DocumentAlreadyExistsError(
                "You have already uploaded this document."
            )

        # 2. Create document
        document = Document(
            user_id=user_id,
            filename=filename,
            file_path=file_path,
            file_hash=file_hash,
            status=DocumentStatus.PENDING
        )

        # 3. Save document
        created_document = await self.document_repository.create(document)

        return created_document

    async def upload_document(
    self,
    user_id: uuid.UUID,
    file: UploadFile
) -> Document:

        original_filename = file.filename

        # 1. Validate and save the uploaded file
        file_path, file_hash = await self.file_service.save_file(file)

        try:
            # 2. Register document metadata in the database
            document = await self.create_document(
                user_id=user_id,
                filename=original_filename,
                file_path=file_path,
                file_hash=file_hash
            )

            return document

        except Exception:
            # 3. Remove the stored file if database registration fails
            self.file_service.delete_file(file_path)
            raise
