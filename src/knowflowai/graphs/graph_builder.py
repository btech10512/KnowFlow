from langgraph.graph import StateGraph, START, END

from knowflowai.graphs.state import RAGState
from knowflowai.graphs.nodes import (
    rewrite_query_node,
    retrieve_node,
    build_context_node,
    generate_node,
    fallback_node,
    route_after_context,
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
        "build_context",
        lambda state: build_context_node(state, context_builder_service),
    )

    builder.add_node(
        "generate",
        lambda state: generate_node(state, generation_service),
    )

    builder.add_node("fallback", fallback_node)

    builder.add_edge(START, "rewrite_query")
    builder.add_edge("rewrite_query", "retrieve")
    builder.add_edge("retrieve", "build_context")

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