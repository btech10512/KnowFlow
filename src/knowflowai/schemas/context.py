from uuid import UUID

from pydantic import BaseModel, Field


class ContextSource(BaseModel):
    document_id: UUID
    chunk_index: int = Field(ge=0)
    score: float


class ContextResponse(BaseModel):
    query: str
    context: str
    sources: list[ContextSource]
    total_sources: int