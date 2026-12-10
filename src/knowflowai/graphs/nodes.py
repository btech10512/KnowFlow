from knowflowai.graphs.state import RAGState
from knowflowai.services.retrieval_service import RetrievalService
from knowflowai.services.context_builder_service import ContextBuilderService
from knowflowai.services.generation_service import GenerationService
from knowflowai.services.query_rewriter_service import QueryRewriterService
from knowflowai.schemas.generation import GenerationRequest, GenerationResponse
def retrieve_node(
    state: RAGState,
    retrieval_service: RetrievalService
) -> dict:
    retrieval_result = retrieval_service.retrieve(
        question=state["retrieval_query"],
        user_id=state["user_id"],
        limit=state["limit"],
        document_id=state["document_id"],
        score_threshold=state["score_threshold"],
    )
    return {
        "retrieval_result": retrieval_result
    }

def build_context_node(
    state: RAGState,
    context_builder_service: ContextBuilderService,
) -> dict:
    context_result = context_builder_service.build_context(
        state["retrieval_result"]
    )

    return {
        "context_result": context_result
    }


def generate_node(
    state: RAGState,
    generation_service: GenerationService,
) -> dict:
    context_result = state["context_result"]

    generation_request = GenerationRequest(
        query=state["query"],
        context=context_result.context,
        conversation_history=state["conversation_history"],
    )

    generation_result = generation_service.generate(
        generation_request
    )

    return {
        "generation_result": generation_result
    }


def route_after_context(state: RAGState) -> str:
    context_result = state["context_result"]

    if context_result.total_sources > 0:
        return "generate"

    return "fallback"

FALLBACK_ANSWER = (
    "I could not find enough information in the provided documents."
)


def fallback_node(state: RAGState) -> dict:
    return {
        "generation_result": GenerationResponse(
            query=state["query"],
            answer=FALLBACK_ANSWER,
        )
    }

def rewrite_query_node(
    state: RAGState,
    query_rewriter_service: QueryRewriterService,
) -> dict:
    retrieval_query = query_rewriter_service.rewrite(
        query=state["query"],
        conversation_history=state["conversation_history"],
    )

    return {
        "retrieval_query": retrieval_query,
    }