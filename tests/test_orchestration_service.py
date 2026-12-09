
from unittest.mock import MagicMock

import pytest

from knowflowai.schemas.rag import RAGRequest
from knowflowai.schemas.retrieval import (
    RetrievalResponse,
    RetrievedChunk,
)
from knowflowai.schemas.context import (
    ContextResponse,
    ContextSource,
)
from knowflowai.schemas.generation import GenerationResponse

from knowflowai.services.orchestration_service import OrchestrationService


@pytest.fixture
def orchestration_dependencies():
    retrieval_service = MagicMock()
    context_builder_service = MagicMock()
    generation_service = MagicMock()

    service = OrchestrationService(
        retrieval_service=retrieval_service,
        context_builder_service=context_builder_service,
        generation_service=generation_service,
    )

    return (
        service,
        retrieval_service,
        context_builder_service,
        generation_service,
    )


@pytest.fixture
def rag_request():
    return RAGRequest(
        query="Which technologies does KnowFlowAI use?",
    )


@pytest.fixture
def retrieval_response():
    return RetrievalResponse(
        query="Which technologies does KnowFlowAI use?",
        results=[
            RetrievedChunk(
                text="KnowFlowAI uses FastAPI, Ollama, and Qdrant.",
                document_id="11111111-1111-4111-8111-111111111111",
                chunk_index=0,
                score=0.85,
            )
        ],
        total_results=1,
    )


@pytest.fixture
def context_response():
    return ContextResponse(
        query="Which technologies does KnowFlowAI use?",
        context="KnowFlowAI uses FastAPI, Ollama, and Qdrant.",
        sources=[
            ContextSource(
                document_id="11111111-1111-4111-8111-111111111111",
                chunk_index=0,
                score=0.85,
            )
        ],
        total_sources=1,
    )


def test_answer_success(
    orchestration_dependencies,
    rag_request,
    retrieval_response,
    context_response,
):
    (
        service,
        retrieval_service,
        context_builder_service,
        generation_service,
    ) = orchestration_dependencies

    retrieval_service.retrieve.return_value = retrieval_response
    context_builder_service.build_context.return_value = context_response

    generation_service.generate.return_value = GenerationResponse(
        query=rag_request.query,
        answer="FastAPI, Ollama, and Qdrant.",
    )

    result = service.answer(rag_request, user_id="user-123")

    assert result.query == rag_request.query
    assert result.answer == "FastAPI, Ollama, and Qdrant."
    assert result.total_sources == 1
    assert len(result.sources) == 1

    retrieval_service.retrieve.assert_called_once()
    context_builder_service.build_context.assert_called_once_with(
        retrieval_response
    )
    generation_service.generate.assert_called_once()


def test_answer_passes_retrieval_parameters(
    orchestration_dependencies,
    rag_request,
    retrieval_response,
    context_response,
):
    (
        service,
        retrieval_service,
        context_builder_service,
        generation_service,
    ) = orchestration_dependencies

    retrieval_service.retrieve.return_value = retrieval_response
    context_builder_service.build_context.return_value = context_response
    generation_service.generate.return_value = GenerationResponse(
        query=rag_request.query,
        answer="Test answer",
    )

    service.answer(rag_request, user_id="user-123")

    assert retrieval_service.retrieve.call_args.kwargs == {
        "question": rag_request.query,
        "user_id": "user-123",
        "limit": 5,
        "document_id": None,
        "score_threshold": None,
    }


def test_answer_without_sources_does_not_call_generation(
    orchestration_dependencies,
    rag_request,
):
    (
        service,
        retrieval_service,
        context_builder_service,
        generation_service,
    ) = orchestration_dependencies

    retrieval_service.retrieve.return_value = RetrievalResponse(
        query=rag_request.query,
        results=[],
        total_results=0,
    )

    context_builder_service.build_context.return_value = ContextResponse(
        query=rag_request.query,
        context="",
        sources=[],
        total_sources=0,
    )

    result = service.answer(rag_request, user_id="user-123")

    assert result.total_sources == 0
    assert result.sources == []
    assert "could not find enough information" in result.answer.lower()

    generation_service.generate.assert_not_called()


def test_answer_rejects_empty_user_id(
    orchestration_dependencies,
    rag_request,
):
    service = orchestration_dependencies[0]

    with pytest.raises(ValueError, match="User ID cannot be empty"):
        service.answer(rag_request, user_id="   ")


def test_answer_passes_document_filter_and_score_threshold(
    orchestration_dependencies,
    retrieval_response,
    context_response,
):
    (
        service,
        retrieval_service,
        context_builder_service,
        generation_service,
    ) = orchestration_dependencies

    document_id = "11111111-1111-4111-8111-111111111111"

    request = RAGRequest(
        query="What is FastAPI?",
        document_id=document_id,
        score_threshold=0.7,
    )

    retrieval_service.retrieve.return_value = retrieval_response
    context_builder_service.build_context.return_value = context_response
    generation_service.generate.return_value = GenerationResponse(
        query=request.query,
        answer="FastAPI is a Python framework.",
    )

    service.answer(request, user_id="user-123")

    assert retrieval_service.retrieve.call_args.kwargs["document_id"] == (
        document_id
    )
    assert retrieval_service.retrieve.call_args.kwargs["score_threshold"] == 0.7
