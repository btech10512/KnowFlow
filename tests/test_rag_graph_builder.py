
from unittest.mock import Mock
import uuid

from knowflowai.graphs.graph_builder import build_rag_graph
from knowflowai.graphs.nodes import FALLBACK_ANSWER
from knowflowai.schemas.retrieval import RetrievalResponse
from knowflowai.schemas.context import ContextResponse, ContextSource
from knowflowai.schemas.generation import GenerationResponse


def test_build_rag_graph_compiles():
    graph = build_rag_graph(
        retrieval_service=Mock(),
        context_builder_service=Mock(),
        generation_service=Mock(),
        query_rewriter_service=Mock(),
        retrieval_evaluator_service=Mock(),
    )

    assert graph is not None


def test_build_rag_graph_contains_expected_nodes():
    graph = build_rag_graph(
        retrieval_service=Mock(),
        context_builder_service=Mock(),
        generation_service=Mock(),
        query_rewriter_service=Mock(),
        retrieval_evaluator_service=Mock(),
    )

    graph_nodes = graph.get_graph().nodes

    expected_nodes = {
        "retrieve",
        "build_context",
        "generate",
        "fallback",
    }

    assert expected_nodes.issubset(graph_nodes.keys())


# def test_rag_graph_generates_answer_when_context_exists():
#     retrieval_service = Mock()
#     context_builder_service = Mock()
#     generation_service = Mock()

#     retrieval_service.retrieve.return_value = RetrievalResponse(
#         query="What is RAG?",
#         results=[],
#         total_results=0,
#     )

#     context_builder_service.build_context.return_value = ContextResponse(
#         query="What is RAG?",
#         context="RAG combines retrieval and generation.",
#         sources=[
#             ContextSource(
#                 document_id=uuid.uuid4(),
#                 chunk_index=0,
#                 score=0.95,
#             )
#         ],
#         total_sources=1,
#     )

#     generation_service.generate.return_value = GenerationResponse(
#         query="What is RAG?",
#         answer="RAG combines retrieval and generation.",
#     )

#     graph = build_rag_graph(
#         retrieval_service,
#         context_builder_service,
#         generation_service,
#     )

#     result = graph.invoke({
#         "query": "What is RAG?",
#         "user_id": "user-123",
#         "limit": 5,
#         "document_id": None,
#         "score_threshold": None,
#         "conversation_history": [],
#     })

#     assert result["generation_result"].answer == (
#         "RAG combines retrieval and generation."
#     )

#     retrieval_service.retrieve.assert_called_once()
#     context_builder_service.build_context.assert_called_once()
#     generation_service.generate.assert_called_once()


# def test_rag_graph_uses_fallback_when_no_context_exists():
#     retrieval_service = Mock()
#     context_builder_service = Mock()
#     generation_service = Mock()

#     retrieval_service.retrieve.return_value = RetrievalResponse(
#         query="What is RAG?",
#         results=[],
#         total_results=0,
#     )

#     context_builder_service.build_context.return_value = ContextResponse(
#         query="What is RAG?",
#         context="",
#         sources=[],
#         total_sources=0,
#     )

#     graph = build_rag_graph(
#         retrieval_service,
#         context_builder_service,
#         generation_service,
#     )

#     result = graph.invoke({
#         "query": "What is RAG?",
#         "user_id": "user-123",
#         "limit": 5,
#         "document_id": None,
#         "score_threshold": None,
#         "conversation_history": [],
#     })

#     assert result["generation_result"].answer == FALLBACK_ANSWER

#     retrieval_service.retrieve.assert_called_once()
#     context_builder_service.build_context.assert_called_once()
#     generation_service.generate.assert_not_called()
