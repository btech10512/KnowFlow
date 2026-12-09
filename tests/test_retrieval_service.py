import uuid
from types import SimpleNamespace

from knowflowai.schemas.retrieval import RetrievalResponse
from unittest.mock import MagicMock

import pytest

from knowflowai.services.retrieval_service import RetrievalService


@pytest.fixture
def retrieval_service():
    embedding_service = MagicMock()
    vector_store_service = MagicMock()

    service = RetrievalService(
        embedding_service=embedding_service,
        vector_store_service=vector_store_service,
    )

    return service, embedding_service, vector_store_service


def test_retrieve_success(retrieval_service):
    service, embedding_service, vector_store_service = retrieval_service

    question = "What is FastAPI?"
    user_id = "user-123"
    embedding = [0.1] * 768
    # expected_results = ["result-1", "result-2"]
    document_id = uuid.uuid4()

    expected_points = [
        SimpleNamespace(
            payload={
                "text": "FastAPI is a Python web framework.",
                "document_id": str(document_id),
                "chunk_index": 0,
            },
            score=0.85,
        )
    ]
    embedding_service.generate_embedding.return_value = embedding
    vector_store_service.search.return_value = expected_points


    results = service.retrieve(
        question=question,
        user_id=user_id,
        limit=3,
        
    )
    embedding_service.generate_embedding.assert_called_once_with(question)
    # vector_store_service.search.return_value = expected_results


    vector_store_service.search.assert_called_once_with(
        query_embedding=embedding,
        user_id=user_id,
        limit=3,
        document_id=None,
        score_threshold=None,
    )

    assert isinstance(results, RetrievalResponse)
    assert results.query == question
    assert results.total_results == 1
    assert len(results.results) == 1

    assert results.results[0].text == (
        "FastAPI is a Python web framework."
    )
    assert results.results[0].document_id == document_id
    assert results.results[0].chunk_index == 0
    assert results.results[0].score == 0.85


def test_retrieve_with_empty_question(retrieval_service):
    service, embedding_service, vector_store_service = retrieval_service

    with pytest.raises(ValueError, match="Question cannot be empty"):
        service.retrieve(
            question="   ",
            user_id="user-123",
        )

    embedding_service.generate_embedding.assert_not_called()
    vector_store_service.search.assert_not_called()


def test_retrieve_with_empty_user_id(retrieval_service):
    service, embedding_service, vector_store_service = retrieval_service

    with pytest.raises(ValueError, match="User ID cannot be empty"):
        service.retrieve(
            question="What is FastAPI?",
            user_id="",
        )

    embedding_service.generate_embedding.assert_not_called()
    vector_store_service.search.assert_not_called()


def test_retrieve_with_invalid_limit(retrieval_service):
    service, embedding_service, vector_store_service = retrieval_service

    with pytest.raises(ValueError, match="Limit must be greater than zero"):
        service.retrieve(
            question="What is FastAPI?",
            user_id="user-123",
            limit=0,
        )

    embedding_service.generate_embedding.assert_not_called()
    vector_store_service.search.assert_not_called()


def test_retrieve_when_embedding_generation_fails(retrieval_service):
    service, embedding_service, vector_store_service = retrieval_service

    embedding_service.generate_embedding.side_effect = RuntimeError(
        "Embedding generation failed"
    )

    with pytest.raises(RuntimeError, match="Embedding generation failed"):
        service.retrieve(
            question="What is FastAPI?",
            user_id="user-123",
        )

    vector_store_service.search.assert_not_called()


def test_retrieve_when_vector_search_fails(retrieval_service):
    service, embedding_service, vector_store_service = retrieval_service

    embedding_service.generate_embedding.return_value = [0.1] * 768

    vector_store_service.search.side_effect = RuntimeError(
        "Vector search failed"
    )

    with pytest.raises(RuntimeError, match="Vector search failed"):
        service.retrieve(
            question="What is FastAPI?",
            user_id="user-123",
        )

    embedding_service.generate_embedding.assert_called_once()
    vector_store_service.search.assert_called_once()


def test_retrieve_returns_empty_response(retrieval_service):
    service, embedding_service, vector_store_service = retrieval_service

    embedding_service.generate_embedding.return_value = [0.1] * 768
    vector_store_service.search.return_value = []

    results = service.retrieve(
        question="What is FastAPI?",
        user_id="user-123",
    )

    assert isinstance(results, RetrievalResponse)
    assert results.query == "What is FastAPI?"
    assert results.results == []
    assert results.total_results == 0

def test_retrieve_without_document_id(retrieval_service):
    service, embedding_service, vector_store_service = retrieval_service

    embedding_service.generate_embedding.return_value = [0.1] * 768
    vector_store_service.search.return_value = []

    results = service.retrieve(
        question="What is FastAPI?",
        user_id="user-123",
    )

    vector_store_service.search.assert_called_once_with(
        query_embedding=[0.1] * 768,
        user_id="user-123",
        limit=5,
        document_id=None,
        score_threshold=None,
    )

    assert results.total_results == 0

def test_retrieve_with_document_id(retrieval_service):
    service, embedding_service, vector_store_service = retrieval_service

    document_id = str(uuid.uuid4())

    embedding_service.generate_embedding.return_value = [0.1] * 768
    vector_store_service.search.return_value = []

    results = service.retrieve(
        question="What is FastAPI?",
        user_id="user-123",
        document_id=document_id,
    )

    vector_store_service.search.assert_called_once_with(
        query_embedding=[0.1] * 768,
        user_id="user-123",
        limit=5,
        document_id=document_id,
        score_threshold=None,
    )

    assert results.total_results == 0


def test_retrieve_rejects_empty_document_id(retrieval_service):
    service, embedding_service, vector_store_service = retrieval_service

    with pytest.raises(ValueError, match="Document ID cannot be empty"):
        service.retrieve(
            question="What is FastAPI?",
            user_id="user-123",
            document_id="",
        )

    embedding_service.generate_embedding.assert_not_called()
    vector_store_service.search.assert_not_called()

def test_retrieve_with_score_threshold(retrieval_service):
    service, embedding_service, vector_store_service = retrieval_service

    embedding_service.generate_embedding.return_value = [0.1] * 768
    vector_store_service.search.return_value = []

    service.retrieve(
        question="What is FastAPI?",
        user_id="user-123",
        score_threshold=0.7,
    )

    vector_store_service.search.assert_called_once_with(
        query_embedding=[0.1] * 768,
        user_id="user-123",
        limit=5,
        document_id=None,
        score_threshold=0.7,
    )

def test_retrieve_rejects_invalid_score_threshold(retrieval_service):
    service, embedding_service, vector_store_service = retrieval_service

    with pytest.raises(
        ValueError,
        match="Score threshold must be between 0 and 1",
    ):
        service.retrieve(
            question="What is FastAPI?",
            user_id="user-123",
            score_threshold=1.5,
        )

    embedding_service.generate_embedding.assert_not_called()
    vector_store_service.search.assert_not_called()