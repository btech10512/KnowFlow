from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from knowflowai.services.query_rewriter_service import QueryRewriterService
from knowflowai.schemas.evaluation import (
    ChunkEvaluation,
    RetrievalEvaluationResponse,
)
from knowflowai.schemas.retrieval import (
    RetrievalResponse,
    RetrievedChunk,
)

@pytest.fixture
def llm_provider():
    return Mock()


@pytest.fixture
def service(llm_provider):
    return QueryRewriterService(llm_provider=llm_provider)


def test_rewrite_returns_original_query_without_history(service, llm_provider):
    query = "What is RAG?"

    result = service.rewrite(query, [])

    assert result == query
    llm_provider.generate.assert_not_called()


def test_rewrite_rejects_empty_query(service):
    with pytest.raises(ValueError, match="Query cannot be empty"):
        service.rewrite("   ", [])


def test_rewrite_uses_llm_provider(service, llm_provider):
    llm_provider.generate.return_value = "What is retrieval augmented generation?"

    history = [
        SimpleNamespace(sender="user", content="Explain RAG."),
        SimpleNamespace(sender="assistant", content="RAG combines retrieval and generation."),
    ]

    result = service.rewrite("How does it work?", history)

    assert result == "What is retrieval augmented generation?"
    llm_provider.generate.assert_called_once()


def test_rewrite_returns_original_query_for_empty_model_response(
    service,
    llm_provider,
):
    llm_provider.generate.return_value = "   "
    query = "How does it work?"

    history = [
        SimpleNamespace(sender="user", content="Explain RAG."),
    ]

    result = service.rewrite(query, history)

    assert result == query


def test_rewrite_falls_back_when_provider_fails(service, llm_provider):
    llm_provider.generate.side_effect = RuntimeError("LLM unavailable")
    query = "How does it work?"

    history = [
        SimpleNamespace(sender="user", content="Explain RAG."),
    ]

    result = service.rewrite(query, history)

    assert result == query


def test_rewrite_includes_history_and_query_in_prompt(service, llm_provider):
    llm_provider.generate.return_value = "How does retrieval work in RAG?"

    history = [
        SimpleNamespace(sender="user", content="Explain RAG."),
        SimpleNamespace(sender="assistant", content="RAG uses document retrieval."),
    ]

    service.rewrite("How does it work?", history)

    prompt = llm_provider.generate.call_args.args[0]

    assert "Explain RAG." in prompt
    assert "RAG uses document retrieval." in prompt
    assert "How does it work?" in prompt
    assert "Do not answer the question." in prompt



@pytest.fixture
def retrieval():
    return RetrievalResponse(
        query="How does KnowFlowAI work?",
        results=[
            RetrievedChunk(
                text="KnowFlowAI uses FastAPI and Qdrant for document retrieval.",
                document_id="11111111-1111-4111-8111-111111111111",
                chunk_index=0,
                score=0.85,
            ),
            RetrievedChunk(
                text="The project uses a frontend dashboard.",
                document_id="11111111-1111-4111-8111-111111111111",
                chunk_index=1,
                score=0.65,
            ),
        ],
        total_results=2,
    )


@pytest.fixture
def retrieval_evaluation():
    return RetrievalEvaluationResponse(
        evaluations=[
            ChunkEvaluation(
                chunk_position=0,
                is_relevant=True,
                reason="Explains the retrieval architecture.",
            ),
            ChunkEvaluation(
                chunk_position=1,
                is_relevant=False,
                reason="Does not explain the retrieval architecture.",
            ),
        ]
    )


def test_refine_uses_llm_provider(
    service,
    llm_provider,
    retrieval,
    retrieval_evaluation,
):
    llm_provider.generate.return_value = (
        "KnowFlowAI document retrieval architecture using FastAPI and Qdrant"
    )

    result = service.refine(
        query="How does KnowFlowAI work?",
        retrieval=retrieval,
        evaluation=retrieval_evaluation,
    )

    assert result == (
        "KnowFlowAI document retrieval architecture using FastAPI and Qdrant"
    )
    llm_provider.generate.assert_called_once()


def test_refine_includes_query_and_evaluation_feedback(
    service,
    llm_provider,
    retrieval,
    retrieval_evaluation,
):
    llm_provider.generate.return_value = "Improved retrieval query"

    service.refine(
        query="How does KnowFlowAI work?",
        retrieval=retrieval,
        evaluation=retrieval_evaluation,
    )

    prompt = llm_provider.generate.call_args.args[0]

    assert "How does KnowFlowAI work?" in prompt
    assert "KnowFlowAI uses FastAPI and Qdrant" in prompt
    assert "Does not explain the retrieval architecture" in prompt


def test_refine_rejects_empty_query(
    service,
    retrieval,
    retrieval_evaluation,
):
    with pytest.raises(ValueError, match="Query cannot be empty"):
        service.refine(
            query="   ",
            retrieval=retrieval,
            evaluation=retrieval_evaluation,
        )


def test_refine_returns_original_query_for_empty_model_response(
    service,
    llm_provider,
    retrieval,
    retrieval_evaluation,
):
    llm_provider.generate.return_value = "   "
    query = "How does KnowFlowAI work?"

    result = service.refine(
        query=query,
        retrieval=retrieval,
        evaluation=retrieval_evaluation,
    )

    assert result == query


def test_refine_falls_back_when_provider_fails(
    service,
    llm_provider,
    retrieval,
    retrieval_evaluation,
):
    llm_provider.generate.side_effect = RuntimeError("LLM unavailable")
    query = "How does KnowFlowAI work?"

    result = service.refine(
        query=query,
        retrieval=retrieval,
        evaluation=retrieval_evaluation,
    )

    assert result == query
