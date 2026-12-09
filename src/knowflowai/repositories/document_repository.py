from sqlmodel import select
from sqlalchemy.ext.asyncio import AsyncSession
import uuid
from knowflowai.models.document import Document, DocumentStatus
from sqlalchemy import update

class DocumentRepository:
    def __init__(self, session: AsyncSession):
        self.session = session
    async def get_by_id(self, document_id: uuid.UUID) -> Document | None:
        return await self.session.get(Document, document_id)

    async def get_by_user_id(self, user_id: uuid.UUID) -> list[Document]:
        statement = select(Document).where(Document.user_id == user_id)
        result = await self.session.execute(statement)
        return list(result.scalars().all())

    async def get_all(self) -> list[Document]:
        statement = select(Document)
        result = await self.session.execute(statement)
        return list(result.scalars().all())

    async def create(self, document: Document) -> Document:
        self.session.add(document)
        await self.session.commit()
        await self.session.refresh(document)
        return document

    async def update(self, document: Document) -> Document | None:
        existing_document = await self.get_by_id(document.id)
        if not existing_document:
            return None

        # Copy updated attributes onto the tracked database instance
        document_data = document.model_dump(exclude_unset=True)
        for key, value in document_data.items():
            setattr(existing_document, key, value)

        self.session.add(existing_document)
        await self.session.commit()
        await self.session.refresh(existing_document)
        return existing_document
    async def update_status(
    self,
    document_id: uuid.UUID,
    status: DocumentStatus,
    total_chunks: int | None = None,
) -> Document | None:

        document = await self.get_by_id(document_id)

        if not document:
            return None

        document.status = status

        if total_chunks is not None:
            document.total_chunks = total_chunks

        self.session.add(document)
        await self.session.flush()

        return document
    
    async def delete(self, document_id: uuid.UUID) -> bool:
        existing_document = await self.get_by_id(document_id)
        if not existing_document:
            return False

        await self.session.delete(existing_document)
        await self.session.commit()
        return True

    async def get_by_file_hash(
    self,
    user_id: uuid.UUID,
    file_hash: str
) -> Document | None:

        statement = select(Document).where(
            Document.user_id == user_id,
            Document.file_hash == file_hash
        )

        result = await self.session.execute(statement)

        return result.scalars().first()

    async def claim_for_ingestion(self, document_id: uuid.UUID,) -> Document | None:
        statement = (
        update(Document)
        .where(
            Document.id == document_id,
            Document.status == DocumentStatus.PENDING,
        )
        .values(status=DocumentStatus.PROCESSING)
        .execution_options(synchronize_session="fetch")
    )

        result = await self.session.execute(statement)

        if result.rowcount != 1:
            return None

        await self.session.commit()

        document = await self.get_by_id(document_id)

        return document
            