from pydantic import BaseModel, Field


class ChunkEvaluation(BaseModel):
    chunk_position: int = Field(ge=0)
    is_relevant: bool
    reason: str


class RetrievalEvaluationResponse(BaseModel):
    evaluations: list[ChunkEvaluation]


class RetrievalEvaluationSummary(BaseModel):
    total_chunks: int = Field(ge=0)
    relevant_chunks: int = Field(ge=0)
    rejected_chunks: int = Field(ge=0)
    evaluations: list[ChunkEvaluation]