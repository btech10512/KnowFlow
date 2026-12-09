
from uuid import UUID

from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
    text: str
    document_id: UUID
    chunk_index: int = Field(ge=0)
    score: float


class RetrievalResponse(BaseModel):
    query: str
    results: list[RetrievedChunk]
    total_results: int
