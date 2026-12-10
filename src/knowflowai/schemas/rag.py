
from uuid import UUID

from pydantic import BaseModel, Field

from knowflowai.schemas.context import ContextSource
from knowflowai.schemas.evaluation import RetrievalEvaluationSummary


class RAGRequest(BaseModel):
    query: str = Field(min_length=1)
    limit: int = Field(default=5, gt=0)
    document_id: UUID | None = None
    score_threshold: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )


class RAGResponse(BaseModel):
    query: str
    answer: str
    sources: list[ContextSource]
    total_sources: int
    retrieval_evaluation: RetrievalEvaluationSummary | None = None