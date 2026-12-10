
from pydantic import BaseModel, Field


class ChunkEvaluation(BaseModel):
    chunk_position: int = Field(ge=0)
    is_relevant: bool
    reason: str


class RetrievalEvaluationResponse(BaseModel):
    evaluations: list[ChunkEvaluation]
