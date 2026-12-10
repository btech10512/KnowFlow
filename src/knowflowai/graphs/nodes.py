from knowflowai.graphs.state import RAGState
from knowflowai.services.retrieval_service import RetrievalService
from knowflowai.services.context_builder_service import ContextBuilderService
from knowflowai.services.generation_service import GenerationService
from knowflowai.services.query_rewriter_service import QueryRewriterService
from knowflowai.schemas.generation import GenerationRequest, GenerationResponse
from knowflowai.services.retrieval_evaluator_service import (
    RetrievalEvaluatorService,
)
from knowflowai.schemas.retrieval import RetrievalResponse
MIN_RELEVANT_CHUNKS = 2
MAX_RETRIEVAL_RETRIES = 1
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
        state["evaluated_retrieval_result"]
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

def evaluate_retrieval_node(
    state: RAGState,
    retrieval_evaluator_service: RetrievalEvaluatorService,
) -> dict:
    retrieval_result = state["retrieval_result"]

    evaluation = retrieval_evaluator_service.evaluate(
        query=retrieval_result.query,
        retrieval=retrieval_result,
    )

    relevant_chunks = [
        retrieval_result.results[item.chunk_position]
        for item in evaluation.evaluations
        if (
            item.is_relevant
            and 0 <= item.chunk_position < len(retrieval_result.results)
        ) 
    ]

    evaluated_retrieval = RetrievalResponse(
        query=retrieval_result.query,
        results=relevant_chunks,
        total_results=len(relevant_chunks),
    )

    return {
        "retrieval_evaluation": evaluation,
        "evaluated_retrieval_result": evaluated_retrieval,
    }


def route_after_evaluation(state: RAGState) -> str:
    evaluated = state["evaluated_retrieval_result"]
    retry_count = state.get("retrieval_retry_count", 0)

    # No retrieved evidence to guide query refinement.
    if not state["retrieval_result"].results:
        return "build_context"

    if evaluated.total_results >= MIN_RELEVANT_CHUNKS:
        return "build_context"

    if retry_count >= MAX_RETRIEVAL_RETRIES:
        return "build_context"

    return "refine_query"


def refine_query_node(
    state: RAGState,
    query_rewriter_service: QueryRewriterService,
) -> dict:
    current_query = state["retrieval_query"]

    refined_query = query_rewriter_service.refine(
        query=current_query,
        retrieval=state["retrieval_result"],
        evaluation=state["retrieval_evaluation"],
    ).strip()

    changed = bool(refined_query) and (
        refined_query != current_query.strip()
    )

    return {
        "retrieval_query": refined_query if changed else current_query,
        "retrieval_retry_count": (
            state.get("retrieval_retry_count", 0) + 1
        ),
        "refinement_changed": changed,
    }


def route_after_refinement(state: RAGState) -> str:
    if state.get("refinement_changed", False):
        return "retrieve"

    return "build_context"