
import uuid

import pytest

from knowflowai.schemas.retrieval import (
    RetrievalResponse,
    RetrievedChunk,
)
from knowflowai.services.context_builder_service import (
    ContextBuilderService,
)


@pytest.fixture
def context_builder():
    return ContextBuilderService()


@pytest.fixture
def retrieval_response():
    document_id = uuid.uuid4()

    return RetrievalResponse(
        query="What is KnowFlowAI?",
        results=[
            RetrievedChunk(
                text="KnowFlowAI is a local Agentic RAG application.",
                document_id=document_id,
                chunk_index=0,
                score=0.92,
            ),
            RetrievedChunk(
                text="It uses FastAPI, Ollama, and Qdrant.",
                document_id=document_id,
                chunk_index=1,
                score=0.87,
            ),
        ],
        total_results=2,
    )


def test_build_context_success(context_builder, retrieval_response):
    result = context_builder.build_context(retrieval_response)

    assert result.query == "What is KnowFlowAI?"

    assert "KnowFlowAI is a local Agentic RAG application." in result.context
    assert "It uses FastAPI, Ollama, and Qdrant." in result.context

    assert result.total_sources == 2
    assert len(result.sources) == 2


def test_build_context_preserves_source_metadata(
    context_builder,
    retrieval_response,
):
    result = context_builder.build_context(retrieval_response)

    assert result.sources[0].document_id == retrieval_response.results[0].document_id
    assert result.sources[0].chunk_index == 0
    assert result.sources[0].score == 0.92

    assert result.sources[1].chunk_index == 1
    assert result.sources[1].score == 0.87


def test_build_context_separates_chunks(context_builder, retrieval_response):
    result = context_builder.build_context(retrieval_response)

    assert "\n\n" in result.context


def test_build_context_with_empty_results(context_builder):
    retrieval = RetrievalResponse(
        query="What is KnowFlowAI?",
        results=[],
        total_results=0,
    )

    result = context_builder.build_context(retrieval)

    assert result.query == "What is KnowFlowAI?"
    assert result.context == ""
    assert result.sources == []
    assert result.total_sources == 0
def test_build_context_respects_max_context_chars(retrieval_response):
    service = ContextBuilderService(max_context_chars=60)

    result = service.build_context(retrieval_response)

    assert len(result.context) <= 60
    assert result.total_sources == len(result.sources)

def test_context_builder_rejects_zero_max_context_chars():
    with pytest.raises(
        ValueError,
        match="Maximum context size must be greater than zero",
    ):
        ContextBuilderService(max_context_chars=0)

def test_context_builder_rejects_negative_max_context_chars():
    with pytest.raises(
        ValueError,
        match="Maximum context size must be greater than zero",
    ):
        ContextBuilderService(max_context_chars=-100)

