from typing import TypedDict, NotRequired
from knowflowai.schemas.context import ContextResponse
from knowflowai.schemas.retrieval import RetrievalResponse
from knowflowai.schemas.generation import GenerationResponse, ConversationHistoryMessage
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