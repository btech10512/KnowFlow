
import uuid

from sqlmodel import select
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from knowflowai.models import DocumentChunk


class DocumentChunkRepository:

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create_many(
        self,
        chunks: list[DocumentChunk]
    ) -> list[DocumentChunk]:

        if not chunks:
            return []

        self.session.add_all(chunks)

        await self.session.flush()

        return chunks

    async def get_by_document_id(
        self,
        document_id: uuid.UUID
    ) -> list[DocumentChunk]:

        statement = (
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index)
        )

        result = await self.session.execute(statement)

        return list(result.scalars().all())

    async def delete_by_document_id(
        self,
        document_id: uuid.UUID
    ) -> int:

        statement = (
            delete(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
        )

        result = await self.session.execute(statement)

        return result.rowcount or 0
