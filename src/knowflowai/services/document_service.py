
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
        self.session = document_repository.session

    async def create_document(
    self,
    user_id: uuid.UUID,
    filename: str,
    file_path: str,
    file_hash: str,
) -> Document:
        existing_document = await self.document_repository.get_by_file_hash(
            user_id=user_id,
            file_hash=file_hash,
        )

        if existing_document:
            raise DocumentAlreadyExistsError(
                "You have already uploaded this document."
            )

        document = Document(
            user_id=user_id,
            filename=filename,
            file_path=file_path,
            file_hash=file_hash,
            status=DocumentStatus.PENDING,
        )

        try:
            created_document = await self.document_repository.create(document)
            await self.session.commit()
            return created_document

        except Exception:
            await self.session.rollback()
            raise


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
    user_id: uuid.UUID,
) -> bool:
        document = await self.get_document_by_id(
            document_id=document_id,
            user_id=user_id,
        )

        try:
            deleted = await self.document_repository.delete(document.id)

            if not deleted:
                raise DocumentNotFoundError()

            await self.session.commit()

        except Exception:
            await self.session.rollback()
            raise

        # Delete the physical file only after the database deletion succeeds.
        self.file_service.delete_file(document.file_path)

        return True
    
    async def update_document(
        self,
        document_id: uuid.UUID,
        user_id: uuid.UUID,
        filename: str | None = None,
        file_path: str | None = None,
    ) -> Document:
        document = await self.get_document_by_id(
            document_id=document_id,
            user_id=user_id,
        )

        try:
            if filename is not None:
                document.filename = filename

            if file_path is not None:
                document.file_path = file_path

            updated_document = await self.document_repository.update(document)

            if updated_document is None:
                raise DocumentNotFoundError()

            await self.session.commit()
            return updated_document

        except Exception:
            await self.session.rollback()
            raise

    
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
