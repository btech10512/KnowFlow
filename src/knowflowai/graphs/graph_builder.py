from langgraph.graph import StateGraph, START, END
from knowflowai.services.retrieval_evaluator_service import (
    RetrievalEvaluatorService,
)
from knowflowai.graphs.state import RAGState
from knowflowai.graphs.nodes import (
    rewrite_query_node,
    retrieve_node,
    build_context_node,
    generate_node,
    fallback_node,
    route_after_context,
    evaluate_retrieval_node,
    refine_query_node,
    route_after_evaluation,
    route_after_refinement,
)

from knowflowai.services.retrieval_service import RetrievalService
from knowflowai.services.context_builder_service import ContextBuilderService
from knowflowai.services.generation_service import GenerationService
from knowflowai.services.query_rewriter_service import QueryRewriterService




def build_rag_graph(
    retrieval_service: RetrievalService,
    context_builder_service: ContextBuilderService,
    generation_service: GenerationService,
    query_rewriter_service: QueryRewriterService,
    retrieval_evaluator_service: RetrievalEvaluatorService,
):
    builder = StateGraph(RAGState)

    builder.add_node(
        "rewrite_query",
        lambda state: rewrite_query_node(state, query_rewriter_service),
    )

    builder.add_node(
        "retrieve",
        lambda state: retrieve_node(state, retrieval_service),
    )

    builder.add_node(
        "evaluate_retrieval",
        lambda state: evaluate_retrieval_node(
            state, retrieval_evaluator_service
        ),
    )

    builder.add_node(
        "build_context",
        lambda state: build_context_node(state, context_builder_service),
    )

    builder.add_node(
        "generate",
        lambda state: generate_node(state, generation_service),
    )
    builder.add_node(
        "refine_query",
        lambda state: refine_query_node(state, query_rewriter_service),
    )

    builder.add_node("fallback", fallback_node)

    builder.add_edge(START, "rewrite_query")
    builder.add_edge("rewrite_query", "retrieve")
    builder.add_edge("retrieve", "evaluate_retrieval")
    # builder.add_edge("evaluate_retrieval", "build_context")
    builder.add_conditional_edges(
        "evaluate_retrieval",
        route_after_evaluation,
        {
            "build_context": "build_context",
            "refine_query": "refine_query",
        },
    )

    builder.add_conditional_edges(
        "refine_query",
        route_after_refinement,
        {
            "retrieve": "retrieve",
            "build_context": "build_context",
        },
    )

    builder.add_conditional_edges(
        "build_context",
        route_after_context,
        {
            "generate": "generate",
            "fallback": "fallback",
        },
    )
    builder.add_edge("generate", END)
    builder.add_edge("fallback", END)

    return builder.compile()
