from typing import TypedDict, NotRequired
from knowflowai.schemas.context import ContextResponse
from knowflowai.schemas.retrieval import RetrievalResponse
from knowflowai.schemas.generation import GenerationResponse, ConversationHistoryMessage
from knowflowai.schemas.evaluation import RetrievalEvaluationResponse
class RAGState(TypedDict):
    query: str
    user_id: str
    limit: int
    document_id: str | None
    score_threshold: float | None
    conversation_history: list[ConversationHistoryMessage]
    retrieval_result: NotRequired[RetrievalResponse]
    retrieval_query: NotRequired[str]
    context_result: NotRequired[ContextResponse]
    generation_result: NotRequired[GenerationResponse]
    retrieval_evaluation: NotRequired[RetrievalEvaluationResponse]
    evaluated_retrieval_result: NotRequired[RetrievalResponse]
    retrieval_retry_count: NotRequired[int]
    refinement_changed: NotRequired[bool]