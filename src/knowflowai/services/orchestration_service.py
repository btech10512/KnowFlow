
from knowflowai.graphs.graph_builder import build_rag_graph

from knowflowai.services.retrieval_service import RetrievalService
from knowflowai.services.context_builder_service import ContextBuilderService
from knowflowai.services.generation_service import GenerationService

from knowflowai.schemas.rag import RAGRequest, RAGResponse
from knowflowai.schemas.generation import ConversationHistoryMessage
from knowflowai.services.query_rewriter_service import QueryRewriterService
from knowflowai.services.retrieval_evaluator_service import RetrievalEvaluatorService
from knowflowai.schemas.evaluation import RetrievalEvaluationSummary
class OrchestrationService:

    def __init__(
        self,
        retrieval_service: RetrievalService,
        context_builder_service: ContextBuilderService,
        generation_service: GenerationService,
        query_rewriter_service: QueryRewriterService,
        retrieval_evaluator_service: RetrievalEvaluatorService,
    ):
        self.graph = build_rag_graph(
            retrieval_service=retrieval_service,
            context_builder_service=context_builder_service,
            generation_service=generation_service,
            query_rewriter_service=query_rewriter_service,
            retrieval_evaluator_service=retrieval_evaluator_service,
        )

    def answer(
        self,
        request: RAGRequest,
        user_id: str,
        conversation_history: list[ConversationHistoryMessage] | None = None,
    ) -> RAGResponse:
        """Execute the RAG graph and return a grounded answer."""

        if not user_id or not user_id.strip():
            raise ValueError("User ID cannot be empty")

        state = {
            "query": request.query,
            "user_id": user_id,
            "limit": request.limit,
            "document_id": (
                str(request.document_id)
                if request.document_id
                else None
            ),
            "score_threshold": request.score_threshold,
            "conversation_history": conversation_history or [],
        }

        result = self.graph.invoke(state)

        context_result = result["context_result"]
        generation_result = result["generation_result"]

        retrieval_result = result["retrieval_result"]
        evaluated_retrieval_result = result["evaluated_retrieval_result"]
        evaluation_result = result["retrieval_evaluation"]

        total_chunks = len(retrieval_result.results)
        relevant_chunks = evaluated_retrieval_result.total_results

        evaluation_summary = RetrievalEvaluationSummary(
            total_chunks=total_chunks,
            relevant_chunks=relevant_chunks,
            rejected_chunks=total_chunks - relevant_chunks,
            evaluations=evaluation_result.evaluations,
        )

        return RAGResponse(
            query=request.query,
            answer=generation_result.answer,
            sources=context_result.sources,
            total_sources=context_result.total_sources,
            retrieval_evaluation=evaluation_summary,
        )
