
from knowflowai.services.retrieval_service import RetrievalService
from knowflowai.services.context_builder_service import ContextBuilderService
from knowflowai.services.generation_service import GenerationService

from knowflowai.schemas.rag import RAGRequest, RAGResponse
from knowflowai.schemas.generation import GenerationRequest, ConversationHistoryMessage


class OrchestrationService:

    def __init__(
        self,
        retrieval_service: RetrievalService,
        context_builder_service: ContextBuilderService,
        generation_service: GenerationService,
    ):
        self.retrieval_service = retrieval_service
        self.context_builder_service = context_builder_service
        self.generation_service = generation_service

    def answer(
        self,
        request: RAGRequest,
        user_id: str,
        conversation_history: list[ConversationHistoryMessage] | None = None,
    ) -> RAGResponse:
        """Retrieve context and generate a grounded answer."""

        if not user_id or not user_id.strip():
            raise ValueError("User ID cannot be empty")

        retrieval_result = self.retrieval_service.retrieve(
            question=request.query,
            user_id=user_id,
            limit=request.limit,
            document_id=(
                str(request.document_id)
                if request.document_id
                else None
            ),
            score_threshold=request.score_threshold,
        )

        context_result = self.context_builder_service.build_context(
            retrieval_result
        )

        if not context_result.sources:
            return RAGResponse(
                query=request.query,
                answer=(
                    "I could not find enough information "
                    "in the provided documents."
                ),
                sources=[],
                total_sources=0,
            )

        generation_result = self.generation_service.generate(
            GenerationRequest(
                query=request.query,
                context=context_result.context,
                conversation_history=conversation_history or [],
            )
        )

        return RAGResponse(
            query=request.query,
            answer=generation_result.answer,
            sources=context_result.sources,
            total_sources=context_result.total_sources,
        )
