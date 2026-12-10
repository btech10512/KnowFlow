import uuid
import pytest
from unittest.mock import Mock
from knowflowai.graphs.nodes import generate_node
from knowflowai.graphs.nodes import retrieve_node, route_after_context
from knowflowai.schemas.retrieval import RetrievalResponse
from knowflowai.graphs.nodes import build_context_node, fallback_node, FALLBACK_ANSWER
from knowflowai.schemas.context import ContextResponse, ContextSource
from knowflowai.graphs.nodes import FALLBACK_ANSWER
from knowflowai.graphs.graph_builder import build_rag_graph
from knowflowai.graphs.nodes import rewrite_query_node
from knowflowai.schemas.generation import (
    GenerationRequest,
    GenerationResponse,
    ConversationHistoryMessage,
)
from knowflowai.schemas.retrieval import RetrievalResponse, RetrievedChunk
from knowflowai.graphs.nodes import evaluate_retrieval_node
from knowflowai.schemas.evaluation import (
    ChunkEvaluation,
    RetrievalEvaluationResponse,
)
from knowflowai.graphs.nodes import (
    route_after_evaluation,
    refine_query_node,
    route_after_refinement,
)

@pytest.fixture
def retry_state():
    chunk_1 = RetrievedChunk(
        text="RAG combines retrieval and generation.",
        document_id=uuid.uuid4(),
        chunk_index=0,
        score=0.95,
    )

    chunk_2 = RetrievedChunk(
        text="RAG retrieves relevant document chunks.",
        document_id=uuid.uuid4(),
        chunk_index=1,
        score=0.90,
    )

    retrieval = RetrievalResponse(
        query="What is RAG?",
        results=[chunk_1, chunk_2],
        total_results=2,
    )

    evaluation = RetrievalEvaluationResponse(
        evaluations=[
            ChunkEvaluation(
                chunk_position=0,
                is_relevant=True,
                reason="Explains RAG.",
            ),
            ChunkEvaluation(
                chunk_position=1,
                is_relevant=False,
                reason="Not sufficiently relevant.",
            ),
        ]
    )

    evaluated_retrieval = RetrievalResponse(
        query="What is RAG?",
        results=[chunk_1],
        total_results=1,
    )

    return {
        "query": "What is RAG?",
        "retrieval_query": "What is RAG?",
        "user_id": "user-123",
        "limit": 5,
        "document_id": None,
        "score_threshold": None,
        "conversation_history": [],
        "retrieval_result": retrieval,
        "retrieval_evaluation": evaluation,
        "evaluated_retrieval_result": evaluated_retrieval,
        "retrieval_retry_count": 0,
    }
def test_retrieve_node():
    retrieval_service = Mock()

    expected_result = RetrievalResponse(
        query="What is RAG?",
        results=[],
        total_results=0,
    )

    retrieval_service.retrieve.return_value = expected_result

    state = {
        "query": "What is RAG?",
        "retrieval_query": "What is RAG?",
        "user_id": "user-123",
        "limit": 5,
        "document_id": None,
        "score_threshold": None,
    }

    result = retrieve_node(state, retrieval_service)

    assert result["retrieval_result"] == expected_result

    retrieval_service.retrieve.assert_called_once_with(
        question="What is RAG?",
        user_id="user-123",
        limit=5,
        document_id=None,
        score_threshold=None,
    )

def test_build_context_node():
    context_builder_service = Mock()

    expected_result = ContextResponse(
        query="What is RAG?",
        context="RAG combines retrieval with generation.",
        sources=[],
        total_sources=0,
    )

    context_builder_service.build_context.return_value = expected_result

    state = {
        "evaluated_retrieval_result": Mock(),
    }

    result = build_context_node(state, context_builder_service)

    assert result["context_result"] == expected_result

    context_builder_service.build_context.assert_called_once_with(
        state["evaluated_retrieval_result"]
    )

def test_build_context_node_with_empty_retrieval():
    context_builder_service = Mock()

    retrieval_result = RetrievalResponse(
        query="What is RAG?",
        results=[],
        total_results=0,
    )

    expected_result = ContextResponse(
        query="What is RAG?",
        context="",
        sources=[],
        total_sources=0,
    )

    context_builder_service.build_context.return_value = expected_result

    state = {
        "evaluated_retrieval_result": retrieval_result,
    }

    result = build_context_node(state, context_builder_service)

    assert result["context_result"].context == ""
    assert result["context_result"].total_sources == 0

def test_generate_node():
    generation_service = Mock()

    expected_result = GenerationResponse(
        query="What is RAG?",
        answer="RAG combines retrieval with generation.",
    )

    generation_service.generate.return_value = expected_result

    state = {
        "query": "What is RAG?",
        "conversation_history": [],
        "context_result": ContextResponse(
            query="What is RAG?",
            context="RAG combines retrieval with generation.",
            sources=[],
            total_sources=0,
        ),
    }

    result = generate_node(state, generation_service)

    assert result["generation_result"] == expected_result

    generation_service.generate.assert_called_once()


def test_generate_node_passes_correct_request():
    generation_service = Mock()

    generation_service.generate.return_value = GenerationResponse(
        query="What is RAG?",
        answer="RAG combines retrieval with generation.",
    )

    history = [
        ConversationHistoryMessage(
            sender="user",
            content="Explain retrieval.",
        ),
        ConversationHistoryMessage(
            sender="assistant",
            content="Retrieval finds relevant information.",
        ),
    ]

    context_result = ContextResponse(
        query="What is RAG?",
        context="RAG uses retrieved documents.",
        sources=[],
        total_sources=0,
    )

    state = {
        "query": "What is RAG?",
        "conversation_history": history,
        "context_result": context_result,
    }

    generate_node(state, generation_service)

    generation_service.generate.assert_called_once_with(
        GenerationRequest(
            query="What is RAG?",
            context="RAG uses retrieved documents.",
            conversation_history=history,
        )
    )

def test_generate_node_with_empty_history():
    generation_service = Mock()

    generation_service.generate.return_value = GenerationResponse(
        query="What is RAG?",
        answer="RAG combines retrieval with generation.",
    )

    state = {
        "query": "What is RAG?",
        "conversation_history": [],
        "context_result": ContextResponse(
            query="What is RAG?",
            context="RAG uses retrieved documents.",
            sources=[],
            total_sources=0,
        ),
    }

    generate_node(state, generation_service)

    request = generation_service.generate.call_args.args[0]

    assert request.conversation_history == []

def test_route_after_context_with_sources():
    state = {
        "context_result": ContextResponse(
            query="What is RAG?",
            context="RAG combines retrieval and generation.",
            sources=[
                ContextSource(
                    document_id=uuid.uuid4(),
                    chunk_index=0,
                    score=0.95,
                )
            ],
            total_sources=1,
        )
    }

    result = route_after_context(state)

    assert result == "generate"


def test_route_after_context_without_sources():
    state = {
        "context_result": ContextResponse(
            query="What is RAG?",
            context="",
            sources=[],
            total_sources=0,
        )
    }

    result = route_after_context(state)

    assert result == "fallback"


def test_fallback_node_returns_fallback_response():
    state = {
        "query": "What is RAG?"
    }

    result = fallback_node(state)

    assert result["generation_result"] == GenerationResponse(
        query="What is RAG?",
        answer=FALLBACK_ANSWER,
    )

def test_fallback_node_does_not_require_context():
    state = {
        "query": "What is RAG?"
    }

    result = fallback_node(state)

    assert "generation_result" in result
    assert result["generation_result"].answer == FALLBACK_ANSWER


def test_fallback_node_preserves_query():
    state = {
        "query": "Explain vector databases"
    }

    result = fallback_node(state)

    assert result["generation_result"].query == "Explain vector databases"



def test_rag_graph_generates_answer_when_context_exists():
    query_rewriter_service = Mock()
    query_rewriter_service.rewrite.return_value = (
        "What is retrieval augmented generation?"
    )

    retrieval_service = Mock()
    context_builder_service = Mock()
    generation_service = Mock()
    retrieval_evaluator_service = Mock()

    # Two chunks are retrieved.
    retrieved_chunk = RetrievedChunk(
        text="RAG combines retrieval and generation.",
        document_id=uuid.uuid4(),
        chunk_index=0,
        score=0.95,
    )

    retrieved_chunk_2 = RetrievedChunk(
        text="RAG retrieves relevant documents before generating an answer.",
        document_id=retrieved_chunk.document_id,
        chunk_index=1,
        score=0.90,
    )

    retrieval_service.retrieve.return_value = RetrievalResponse(
        query="What is retrieval augmented generation?",
        results=[retrieved_chunk, retrieved_chunk_2],
        total_results=2,
    )

    # Both chunks are evaluated as relevant.
    retrieval_evaluator_service.evaluate.return_value = (
        RetrievalEvaluationResponse(
            evaluations=[
                ChunkEvaluation(
                    chunk_position=0,
                    is_relevant=True,
                    reason="Directly explains RAG.",
                ),
                ChunkEvaluation(
                    chunk_position=1,
                    is_relevant=True,
                    reason="Explains the retrieval process.",
                ),
            ]
        )
    )

    context_builder_service.build_context.return_value = ContextResponse(
        query="What is retrieval augmented generation?",
        context="RAG combines retrieval and generation.",
        sources=[
            ContextSource(
                document_id=retrieved_chunk.document_id,
                chunk_index=0,
                score=0.95,
            )
        ],
        total_sources=1,
    )

    generation_service.generate.return_value = GenerationResponse(
        query="How does it work?",
        answer="RAG combines retrieval and generation.",
    )

    graph = build_rag_graph(
        retrieval_service,
        context_builder_service,
        generation_service,
        query_rewriter_service,
        retrieval_evaluator_service,
    )

    result = graph.invoke({
        "query": "How does it work?",
        "user_id": "user-123",
        "limit": 5,
        "document_id": None,
        "score_threshold": None,
        "conversation_history": [],
        "retrieval_retry_count": 0,
    })

    # Retrieval should happen only once because both chunks are relevant.
    retrieval_service.retrieve.assert_called_once_with(
        question="What is retrieval augmented generation?",
        user_id="user-123",
        limit=5,
        document_id=None,
        score_threshold=None,
    )

    retrieval_evaluator_service.evaluate.assert_called_once()

    evaluated_retrieval = (
        context_builder_service.build_context.call_args.args[0]
    )

    assert evaluated_retrieval.results == [
        retrieved_chunk,
        retrieved_chunk_2,
    ]
    assert evaluated_retrieval.total_results == 2

    generation_request = generation_service.generate.call_args.args[0]

    assert generation_request.query == "How does it work?"

    query_rewriter_service.rewrite.assert_called_once_with(
        query="How does it work?",
        conversation_history=[],
    )

    # Refinement should not be needed.
    query_rewriter_service.refine.assert_not_called()

    assert result["generation_result"].answer == (
        "RAG combines retrieval and generation."
    )

    context_builder_service.build_context.assert_called_once()
    generation_service.generate.assert_called_once()




def test_rag_graph_uses_fallback_when_no_context_exists():
    retrieval_service = Mock()
    context_builder_service = Mock()
    generation_service = Mock()
    query_rewriter_service = Mock()
    retrieval_evaluator_service = Mock()
    retrieval_evaluator_service.evaluate.return_value = (
        RetrievalEvaluationResponse(evaluations=[])
    )
    query_rewriter_service.rewrite.return_value = "What is RAG?"
    retrieval_service.retrieve.return_value = RetrievalResponse(
        query="What is RAG?",
        results=[],
        total_results=0,
    )

    context_builder_service.build_context.return_value = ContextResponse(
        query="What is RAG?",
        context="",
        sources=[],
        total_sources=0,
    )

    graph = build_rag_graph(
        retrieval_service,
        context_builder_service,
        generation_service,
        query_rewriter_service,
        retrieval_evaluator_service,
    )

    result = graph.invoke({
        "query": "What is RAG?",
        "user_id": "user-123",
        "limit": 5,
        "document_id": None,
        "score_threshold": None,
        "conversation_history": [],
    })

    assert result["generation_result"].answer == FALLBACK_ANSWER

    retrieval_service.retrieve.assert_called_once()
    context_builder_service.build_context.assert_called_once()

    # Critical: LLM generation must be skipped.
    generation_service.generate.assert_not_called()

def test_rewrite_query_node():
    query_rewriter_service = Mock()
    query_rewriter_service.rewrite.return_value = (
        "What is retrieval augmented generation?"
    )

    history = [
        ConversationHistoryMessage(
            sender="user",
            content="Explain RAG.",
        ),
    ]

    state = {
        "query": "How does it work?",
        "conversation_history": history,
    }

    result = rewrite_query_node(state, query_rewriter_service)

    assert result["retrieval_query"] == (
        "What is retrieval augmented generation?"
    )

    query_rewriter_service.rewrite.assert_called_once_with(
        query="How does it work?",
        conversation_history=history,
    )


def test_rewrite_query_node_without_history():
    query_rewriter_service = Mock()
    query_rewriter_service.rewrite.return_value = "What is RAG?"

    state = {
        "query": "What is RAG?",
        "conversation_history": [],
    }

    result = rewrite_query_node(state, query_rewriter_service)

    assert result["retrieval_query"] == "What is RAG?"

    query_rewriter_service.rewrite.assert_called_once()


def test_retrieve_node_uses_rewritten_query():
    retrieval_service = Mock()

    expected_result = RetrievalResponse(
        query="What is retrieval augmented generation?",
        results=[],
        total_results=0,
    )

    retrieval_service.retrieve.return_value = expected_result

    state = {
        "query": "How does it work?",
        "retrieval_query": "What is retrieval augmented generation?",
        "user_id": "user-123",
        "limit": 5,
        "document_id": None,
        "score_threshold": None,
    }

    result = retrieve_node(state, retrieval_service)

    assert result["retrieval_result"] == expected_result

    retrieval_service.retrieve.assert_called_once_with(
        question="What is retrieval augmented generation?",
        user_id="user-123",
        limit=5,
        document_id=None,
        score_threshold=None,
    )



def test_evaluate_retrieval_node_filters_irrelevant_chunks():
    evaluator = Mock()

    chunk_1 = RetrievedChunk(
        text="RAG combines retrieval and generation.",
        document_id=uuid.uuid4(),
        chunk_index=0,
        score=0.95,
    )
    chunk_2 = RetrievedChunk(
        text="Unrelated information about cooking.",
        document_id=uuid.uuid4(),
        chunk_index=1,
        score=0.80,
    )
    chunk_3 = RetrievedChunk(
        text="RAG retrieves relevant document chunks.",
        document_id=uuid.uuid4(),
        chunk_index=2,
        score=0.90,
    )

    retrieval = RetrievalResponse(
        query="What is RAG?",
        results=[chunk_1, chunk_2, chunk_3],
        total_results=3,
    )

    evaluation = RetrievalEvaluationResponse(
        evaluations=[
            ChunkEvaluation(
                chunk_position=0,
                is_relevant=True,
                reason="Explains RAG.",
            ),
            ChunkEvaluation(
                chunk_position=1,
                is_relevant=False,
                reason="Unrelated to RAG.",
            ),
            ChunkEvaluation(
                chunk_position=2,
                is_relevant=True,
                reason="Explains retrieval.",
            ),
        ]
    )

    evaluator.evaluate.return_value = evaluation

    state = {"retrieval_result": retrieval}

    result = evaluate_retrieval_node(state, evaluator)

    assert result["retrieval_evaluation"] == evaluation

    evaluated = result["evaluated_retrieval_result"]

    assert evaluated.results == [chunk_1, chunk_3]
    assert evaluated.total_results == 2
    assert evaluated.query == "What is RAG?"

    # Original retrieval result must remain unchanged.
    assert retrieval.results == [chunk_1, chunk_2, chunk_3]


def test_rag_graph_uses_fallback_when_all_chunks_are_irrelevant():
    retrieval_service = Mock()
    context_builder_service = Mock()
    generation_service = Mock()
    query_rewriter_service = Mock()
    evaluator = Mock()

    chunk = RetrievedChunk(
        text="Unrelated cooking information.",
        document_id=uuid.uuid4(),
        chunk_index=0,
        score=0.90,
    )

    retrieval_service.retrieve.return_value = RetrievalResponse(
        query="What is RAG?",
        results=[chunk],
        total_results=1,
    )

    query_rewriter_service.rewrite.return_value = "What is RAG?"
    query_rewriter_service.refine.return_value = (
        "RAG information retrieval architecture"
    )

    evaluator.evaluate.return_value = RetrievalEvaluationResponse(
        evaluations=[
            ChunkEvaluation(
                chunk_position=0,
                is_relevant=False,
                reason="Not relevant.",
            )
        ]
    )

    context_builder_service.build_context.return_value = ContextResponse(
        query="What is RAG?",
        context="",
        sources=[],
        total_sources=0,
    )

    graph = build_rag_graph(
        retrieval_service,
        context_builder_service,
        generation_service,
        query_rewriter_service,
        evaluator,
    )

    result = graph.invoke({
        "query": "What is RAG?",
        "user_id": "user-123",
        "limit": 5,
        "document_id": None,
        "score_threshold": None,
        "conversation_history": [],
        "retrieval_retry_count": 0,
    })

    # Initial retrieval + exactly one retry.
    assert retrieval_service.retrieve.call_count == 2

    assert retrieval_service.retrieve.call_args_list[0].kwargs["question"] == (
        "What is RAG?"
    )

    assert retrieval_service.retrieve.call_args_list[1].kwargs["question"] == (
        "RAG information retrieval architecture"
    )

    assert evaluator.evaluate.call_count == 2
    query_rewriter_service.refine.assert_called_once()

    context_builder_service.build_context.assert_called_once()

    evaluated_retrieval = (
        context_builder_service.build_context.call_args.args[0]
    )

    assert evaluated_retrieval.results == []
    assert evaluated_retrieval.total_results == 0

    assert result["generation_result"].answer == FALLBACK_ANSWER
    generation_service.generate.assert_not_called()



def test_evaluate_retrieval_node_with_no_retrieved_chunks():
    evaluator = Mock()

    retrieval = RetrievalResponse(
        query="What is RAG?",
        results=[],
        total_results=0,
    )

    evaluator.evaluate.return_value = RetrievalEvaluationResponse(
        evaluations=[]
    )

    result = evaluate_retrieval_node(
        {"retrieval_result": retrieval},
        evaluator,
    )

    assert result["evaluated_retrieval_result"].results == []
    assert result["evaluated_retrieval_result"].total_results == 0

    evaluator.evaluate.assert_called_once_with(
        query="What is RAG?",
        retrieval=retrieval,
    )


def test_rag_graph_uses_fallback_when_all_chunks_are_irrelevant():
    retrieval_service = Mock()
    context_builder_service = Mock()
    generation_service = Mock()
    query_rewriter_service = Mock()
    evaluator = Mock()

    chunk = RetrievedChunk(
        text="Unrelated cooking information.",
        document_id=uuid.uuid4(),
        chunk_index=0,
        score=0.90,
    )

    retrieval_service.retrieve.return_value = RetrievalResponse(
        query="What is RAG?",
        results=[chunk],
        total_results=1,
    )

    query_rewriter_service.rewrite.return_value = "What is RAG?"

    evaluator.evaluate.return_value = RetrievalEvaluationResponse(
        evaluations=[
            ChunkEvaluation(
                chunk_position=0,
                is_relevant=False,
                reason="Not relevant.",
            )
        ]
    )

    context_builder_service.build_context.return_value = ContextResponse(
        query="What is RAG?",
        context="",
        sources=[],
        total_sources=0,
    )

    graph = build_rag_graph(
        retrieval_service,
        context_builder_service,
        generation_service,
        query_rewriter_service,
        evaluator,
    )

    result = graph.invoke({
        "query": "What is RAG?",
        "user_id": "user-123",
        "limit": 5,
        "document_id": None,
        "score_threshold": None,
        "conversation_history": [],
    })

    context_builder_service.build_context.assert_called_once()

    evaluated_retrieval = (
        context_builder_service.build_context.call_args.args[0]
    )

    assert evaluated_retrieval.results == []
    assert evaluated_retrieval.total_results == 0

    assert result["generation_result"].answer == FALLBACK_ANSWER
    generation_service.generate.assert_not_called()


def test_evaluate_retrieval_node_ignores_invalid_chunk_position():
    evaluator = Mock()

    chunk = RetrievedChunk(
        text="RAG combines retrieval and generation.",
        document_id=uuid.uuid4(),
        chunk_index=0,
        score=0.95,
    )

    retrieval = RetrievalResponse(
        query="What is RAG?",
        results=[chunk],
        total_results=1,
    )

    evaluator.evaluate.return_value = RetrievalEvaluationResponse(
        evaluations=[
            ChunkEvaluation(
                chunk_position=0,
                is_relevant=True,
                reason="Relevant.",
            ),
            ChunkEvaluation(
                chunk_position=5,
                is_relevant=True,
                reason="Invalid position.",
            ),
        ]
    )

    result = evaluate_retrieval_node(
        {"retrieval_result": retrieval},
        evaluator,
    )

    evaluated = result["evaluated_retrieval_result"]

    assert evaluated.results == [chunk]
    assert evaluated.total_results == 1

def test_route_after_evaluation_with_enough_relevant_chunks(
    retry_state,
):
    retry_state["evaluated_retrieval_result"].total_results = 2

    result = route_after_evaluation(retry_state)

    assert result == "build_context"


def test_route_after_evaluation_with_insufficient_relevant_chunks(
    retry_state,
):
    result = route_after_evaluation(retry_state)

    assert result == "refine_query"


def test_route_after_evaluation_when_retry_limit_reached(
    retry_state,
):
    retry_state["retrieval_retry_count"] = 1

    result = route_after_evaluation(retry_state)

    assert result == "build_context"


def test_route_after_evaluation_with_empty_retrieval(
    retry_state,
):
    retry_state["retrieval_result"] = RetrievalResponse(
        query="What is RAG?",
        results=[],
        total_results=0,
    )

    retry_state["evaluated_retrieval_result"] = RetrievalResponse(
        query="What is RAG?",
        results=[],
        total_results=0,
    )

    result = route_after_evaluation(retry_state)

    assert result == "build_context"

def test_refine_query_node_updates_query_and_retry_count(
    retry_state,
):
    query_rewriter_service = Mock()
    query_rewriter_service.refine.return_value = (
        "RAG architecture and document retrieval"
    )

    result = refine_query_node(
        retry_state,
        query_rewriter_service,
    )

    assert result["retrieval_query"] == (
        "RAG architecture and document retrieval"
    )
    assert result["retrieval_retry_count"] == 1
    assert result["refinement_changed"] is True

    query_rewriter_service.refine.assert_called_once_with(
        query="What is RAG?",
        retrieval=retry_state["retrieval_result"],
        evaluation=retry_state["retrieval_evaluation"],
    )


def test_refine_query_node_preserves_original_query_when_unchanged(
    retry_state,
):
    query_rewriter_service = Mock()
    query_rewriter_service.refine.return_value = "What is RAG?"

    result = refine_query_node(
        retry_state,
        query_rewriter_service,
    )

    assert result["retrieval_query"] == "What is RAG?"
    assert result["retrieval_retry_count"] == 1
    assert result["refinement_changed"] is False


def test_refine_query_node_increments_existing_retry_count(
    retry_state,
):
    retry_state["retrieval_retry_count"] = 0

    query_rewriter_service = Mock()
    query_rewriter_service.refine.return_value = (
        "Improved RAG retrieval query"
    )

    result = refine_query_node(
        retry_state,
        query_rewriter_service,
    )

    assert result["retrieval_retry_count"] == 1


def test_route_after_refinement_when_query_changed(
    retry_state,
):
    retry_state["refinement_changed"] = True

    result = route_after_refinement(retry_state)

    assert result == "retrieve"


def test_route_after_refinement_when_query_unchanged(
    retry_state,
):
    retry_state["refinement_changed"] = False

    result = route_after_refinement(retry_state)

    assert result == "build_context"



def test_rag_graph_generates_answer_after_successful_refinement():
    retrieval_service = Mock()
    context_builder_service = Mock()
    generation_service = Mock()
    query_rewriter_service = Mock()
    evaluator = Mock()

    document_id = uuid.uuid4()

    first_chunk = RetrievedChunk(
        text="Unrelated information about cooking.",
        document_id=document_id,
        chunk_index=0,
        score=0.90,
    )

    second_chunk_1 = RetrievedChunk(
        text="RAG retrieves relevant documents before generation.",
        document_id=document_id,
        chunk_index=1,
        score=0.95,
    )

    second_chunk_2 = RetrievedChunk(
        text="RAG uses retrieved context to generate grounded answers.",
        document_id=document_id,
        chunk_index=2,
        score=0.92,
    )

    retrieval_service.retrieve.side_effect = [
        RetrievalResponse(
            query="What is RAG?",
            results=[first_chunk],
            total_results=1,
        ),
        RetrievalResponse(
            query="RAG architecture and document retrieval",
            results=[second_chunk_1, second_chunk_2],
            total_results=2,
        ),
    ]

    query_rewriter_service.rewrite.return_value = "What is RAG?"
    query_rewriter_service.refine.return_value = (
        "RAG architecture and document retrieval"
    )

    evaluator.evaluate.side_effect = [
        RetrievalEvaluationResponse(
            evaluations=[
                ChunkEvaluation(
                    chunk_position=0,
                    is_relevant=False,
                    reason="Unrelated.",
                )
            ]
        ),
        RetrievalEvaluationResponse(
            evaluations=[
                ChunkEvaluation(
                    chunk_position=0,
                    is_relevant=True,
                    reason="Explains retrieval.",
                ),
                ChunkEvaluation(
                    chunk_position=1,
                    is_relevant=True,
                    reason="Explains grounded generation.",
                ),
            ]
        ),
    ]

    context_builder_service.build_context.return_value = ContextResponse(
        query="RAG architecture and document retrieval",
        context=(
            "RAG retrieves relevant documents and uses them "
            "to generate grounded answers."
        ),
        sources=[
            ContextSource(
                document_id=document_id,
                chunk_index=1,
                score=0.95,
            ),
            ContextSource(
                document_id=document_id,
                chunk_index=2,
                score=0.92,
            ),
        ],
        total_sources=2,
    )

    generation_service.generate.return_value = GenerationResponse(
        query="What is RAG?",
        answer="RAG retrieves documents and generates grounded answers.",
    )

    graph = build_rag_graph(
        retrieval_service,
        context_builder_service,
        generation_service,
        query_rewriter_service,
        evaluator,
    )

    result = graph.invoke({
        "query": "What is RAG?",
        "user_id": "user-123",
        "limit": 5,
        "document_id": None,
        "score_threshold": None,
        "conversation_history": [],
        "retrieval_retry_count": 0,
    })

    assert retrieval_service.retrieve.call_count == 2
    assert evaluator.evaluate.call_count == 2

    assert retrieval_service.retrieve.call_args_list[1].kwargs["question"] == (
        "RAG architecture and document retrieval"
    )

    query_rewriter_service.refine.assert_called_once()

    evaluated_retrieval = (
        context_builder_service.build_context.call_args.args[0]
    )

    assert evaluated_retrieval.results == [
        second_chunk_1,
        second_chunk_2,
    ]
    assert evaluated_retrieval.total_results == 2

    context_builder_service.build_context.assert_called_once()
    generation_service.generate.assert_called_once()

    assert result["generation_result"].answer == (
        "RAG retrieves documents and generates grounded answers."
    )
