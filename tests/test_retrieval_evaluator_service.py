
import json
import uuid
from unittest.mock import Mock

import pytest

from knowflowai.schemas.retrieval import RetrievedChunk, RetrievalResponse
from knowflowai.services.retrieval_evaluator_service import (
    RetrievalEvaluatorService,
)


@pytest.fixture
def llm_provider():
    return Mock()


@pytest.fixture
def service(llm_provider):
    return RetrievalEvaluatorService(llm_provider=llm_provider)


@pytest.fixture
def retrieval():
    return RetrievalResponse(
        query="What is RAG?",
        results=[
            RetrievedChunk(
                text="RAG combines retrieval and generation.",
                document_id=uuid.uuid4(),
                chunk_index=0,
                score=0.9,
            ),
            RetrievedChunk(
                text="Python is a programming language.",
                document_id=uuid.uuid4(),
                chunk_index=1,
                score=0.8,
            ),
        ],
        total_results=2,
    )


def test_evaluate_classifies_chunks(service, llm_provider, retrieval):
    llm_provider.generate.return_value = json.dumps({
        "evaluations": [
            {
                "chunk_position": 0,
                "is_relevant": True,
                "reason": "Explains RAG.",
            },
            {
                "chunk_position": 1,
                "is_relevant": False,
                "reason": "Unrelated to RAG.",
            },
        ]
    })

    result = service.evaluate("What is RAG?", retrieval)

    assert len(result.evaluations) == 2
    assert result.evaluations[0].is_relevant is True
    assert result.evaluations[1].is_relevant is False
    llm_provider.generate.assert_called_once()


def test_evaluate_skips_llm_for_empty_retrieval(service, llm_provider):
    retrieval = RetrievalResponse(
        query="What is RAG?",
        results=[],
        total_results=0,
    )

    result = service.evaluate("What is RAG?", retrieval)

    assert result.evaluations == []
    llm_provider.generate.assert_not_called()


def test_evaluate_rejects_empty_query(service, retrieval):
    with pytest.raises(ValueError, match="Query cannot be empty"):
        service.evaluate("   ", retrieval)


def test_evaluate_falls_back_on_provider_failure(
    service,
    llm_provider,
    retrieval,
):
    llm_provider.generate.side_effect = RuntimeError("LLM unavailable")

    result = service.evaluate("What is RAG?", retrieval)

    assert len(result.evaluations) == 2
    assert all(item.is_relevant for item in result.evaluations)


def test_evaluate_falls_back_on_invalid_json(
    service,
    llm_provider,
    retrieval,
):
    llm_provider.generate.return_value = "not valid JSON"

    result = service.evaluate("What is RAG?", retrieval)

    assert len(result.evaluations) == 2
    assert all(item.is_relevant for item in result.evaluations)


def test_evaluate_falls_back_on_missing_chunk_position(
    service,
    llm_provider,
    retrieval,
):
    llm_provider.generate.return_value = json.dumps({
        "evaluations": [
            {
                "chunk_position": 0,
                "is_relevant": True,
                "reason": "Relevant.",
            }
        ]
    })

    result = service.evaluate("What is RAG?", retrieval)

    assert len(result.evaluations) == 2
    assert all(item.is_relevant for item in result.evaluations)


def test_evaluate_falls_back_on_duplicate_chunk_positions(
    service,
    llm_provider,
    retrieval,
):
    llm_provider.generate.return_value = json.dumps({
        "evaluations": [
            {
                "chunk_position": 0,
                "is_relevant": True,
                "reason": "Relevant.",
            },
            {
                "chunk_position": 0,
                "is_relevant": False,
                "reason": "Duplicate.",
            },
        ]
    })

    result = service.evaluate("What is RAG?", retrieval)

    assert len(result.evaluations) == 2
    assert all(item.is_relevant for item in result.evaluations)


def test_parse_json_response_with_markdown_fence():
    response = '''```json
    {
        "evaluations": [
            {
                "chunk_position": 0,
                "is_relevant": true,
                "reason": "Relevant chunk"
            }
        ]
    }
    ```'''

    result = RetrievalEvaluatorService._parse_json_response(response)

    assert result["evaluations"][0]["chunk_position"] == 0
    assert result["evaluations"][0]["is_relevant"] is True


def test_evaluate_when_all_chunks_are_irrelevant(
    service,
    llm_provider,
    retrieval,
):
    llm_provider.generate.return_value = json.dumps({
        "evaluations": [
            {
                "chunk_position": 0,
                "is_relevant": False,
                "reason": "Does not answer the question.",
            },
            {
                "chunk_position": 1,
                "is_relevant": False,
                "reason": "Unrelated programming information.",
            },
        ]
    })

    result = service.evaluate(
        "What is database normalization?",
        retrieval,
    )

    assert len(result.evaluations) == 2
    assert all(
        item.is_relevant is False
        for item in result.evaluations
    )
    assert all(
        item.reason != "Evaluation unavailable; retained original chunk."
        for item in result.evaluations
    )


def test_evaluate_falls_back_on_out_of_range_chunk_position(
    service,
    llm_provider,
    retrieval,
):
    llm_provider.generate.return_value = json.dumps({
        "evaluations": [
            {
                "chunk_position": 0,
                "is_relevant": True,
                "reason": "Relevant.",
            },
            {
                "chunk_position": 5,
                "is_relevant": False,
                "reason": "Invalid position.",
            },
        ]
    })

    result = service.evaluate("What is RAG?", retrieval)

    assert len(result.evaluations) == 2
    assert all(item.is_relevant for item in result.evaluations)
    assert all(
        item.reason == "Evaluation unavailable; retained original chunk."
        for item in result.evaluations
    )
