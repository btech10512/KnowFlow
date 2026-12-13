
import pytest
from unittest.mock import patch
from types import SimpleNamespace
from knowflowai.services.embedding_service import EmbeddingService
from knowflowai.services.embedding_service import EmbeddingService, _l2_normalize

@pytest.fixture
def embedding_service():
    return EmbeddingService()


def test_generate_single_embedding(embedding_service):
    fake_embedding = [0.1] * 768

    with patch.object(embedding_service.client, "embed") as mock_embed:
        mock_embed.return_value = {
            "embeddings": [fake_embedding]
        }

        result = embedding_service.generate_embedding(
            "FastAPI is a Python framework"
        )

    assert len(result) == 768
    assert result == fake_embedding
    mock_embed.assert_called_once()


def test_generate_multiple_embeddings(embedding_service):
    fake_embeddings = [
        [0.1] * 768,
        [0.2] * 768,
        [0.3] * 768
    ]

    with patch.object(embedding_service.client, "embed") as mock_embed:
        mock_embed.return_value = {
            "embeddings": fake_embeddings
        }

        result = embedding_service.generate_embeddings([
            "FastAPI",
            "Python",
            "Machine Learning"
        ])

    assert len(result) == 3
    assert all(len(vector) == 768 for vector in result)
    mock_embed.assert_called_once()


def test_generate_embedding_with_empty_text(embedding_service):
    with pytest.raises(ValueError):
        embedding_service.generate_embedding("")


def test_generate_embedding_with_whitespace(embedding_service):
    with pytest.raises(ValueError):
        embedding_service.generate_embedding("   ")


def test_generate_embeddings_with_empty_list(embedding_service):
    with patch.object(embedding_service.client, "embed") as mock_embed:
        result = embedding_service.generate_embeddings([])

    assert result == []
    mock_embed.assert_not_called()


def test_generate_embeddings_with_empty_text_inside_list(embedding_service):
    with pytest.raises(ValueError):
        embedding_service.generate_embeddings([
            "FastAPI",
            "",
            "Python"
        ])


def test_ollama_single_embedding_failure(embedding_service):
    with patch.object(embedding_service.client, "embed") as mock_embed:
        mock_embed.side_effect = Exception("Ollama unavailable")

        with pytest.raises(RuntimeError):
            embedding_service.generate_embedding("FastAPI")


def test_ollama_batch_embedding_failure(embedding_service):
    with patch.object(embedding_service.client, "embed") as mock_embed:
        mock_embed.side_effect = Exception("Ollama unavailable")

        with pytest.raises(RuntimeError):
            embedding_service.generate_embeddings([
                "FastAPI",
                "Python"
            ])

def test_generate_embeddings_in_batches():
    service = EmbeddingService(batch_size=2)

    first_batch = [[0.1] * 768, [0.2] * 768]
    second_batch = [[0.3] * 768, [0.4] * 768]
    third_batch = [[0.5] * 768]

    with patch.object(service.client, "embed") as mock_embed:
        mock_embed.side_effect = [
            {"embeddings": first_batch},
            {"embeddings": second_batch},
            {"embeddings": third_batch},
        ]

        result = service.generate_embeddings([
            "Text 1",
            "Text 2",
            "Text 3",
            "Text 4",
            "Text 5",
        ])

    assert result == first_batch + second_batch + third_batch
    assert len(result) == 5
    assert mock_embed.call_count == 3


def test_generate_embeddings_failure_in_later_batch():
    service = EmbeddingService(batch_size=2)

    with patch.object(service.client, "embed") as mock_embed:
        mock_embed.side_effect = [
            {"embeddings": [[0.1] * 768, [0.2] * 768]},
            Exception("Ollama unavailable"),
        ]

        with pytest.raises(
            RuntimeError,
            match="batch starting at index 2",
        ):
            service.generate_embeddings([
                "Text 1",
                "Text 2",
                "Text 3",
                "Text 4",
            ])

    assert mock_embed.call_count == 2


def test_generate_embeddings_invalid_batch_size():
    with pytest.raises(ValueError):
        EmbeddingService(batch_size=0)


def test_gemini_generate_single_query_embedding():
    service = EmbeddingService(
        provider="gemini",
        model_name="gemini-embedding-001",
        api_key="test-api-key",
        dimensions=768,
    )

    fake_embedding = [0.1] * 768

    fake_response = SimpleNamespace(
        embeddings=[
            SimpleNamespace(values=fake_embedding)
        ]
    )

    with patch.object(
        service.client.models,
        "embed_content",
        return_value=fake_response,
    ) as mock_embed:

        result = service.generate_embedding("What is FastAPI?")

    # assert result == fake_embedding
    assert result == pytest.approx(_l2_normalize(fake_embedding))
    call_kwargs = mock_embed.call_args.kwargs

    assert call_kwargs["model"] == "gemini-embedding-001"
    assert call_kwargs["contents"] == ["What is FastAPI?"]
    assert call_kwargs["config"].task_type == "RETRIEVAL_QUERY"
    assert call_kwargs["config"].output_dimensionality == 768


def test_gemini_generate_document_embeddings():
    service = EmbeddingService(
        provider="gemini",
        model_name="gemini-embedding-001",
        api_key="test-api-key",
        dimensions=768,
    )

    fake_embeddings = [
        [0.1] * 768,
        [0.2] * 768,
    ]

    fake_response = SimpleNamespace(
        embeddings=[
            SimpleNamespace(values=embedding)
            for embedding in fake_embeddings
        ]
    )

    with patch.object(
        service.client.models,
        "embed_content",
        return_value=fake_response,
    ) as mock_embed:

        result = service.generate_embeddings([
            "FastAPI is a Python framework",
            "Qdrant is a vector database",
        ])

    # assert result == fake_embeddings
    assert result == [
        pytest.approx(_l2_normalize(embedding))
        for embedding in fake_embeddings
    ]

    call_kwargs = mock_embed.call_args.kwargs

    assert call_kwargs["config"].task_type == "RETRIEVAL_DOCUMENT"
    assert call_kwargs["config"].output_dimensionality == 768
    assert mock_embed.call_count == 1


def test_gemini_generate_embeddings_in_batches():
    service = EmbeddingService(
        provider="gemini",
        model_name="gemini-embedding-001",
        api_key="test-api-key",
        dimensions=768,
        batch_size=2,
    )

    first_batch = [
        [0.1] * 768,
        [0.2] * 768,
    ]

    second_batch = [
        [0.3] * 768,
    ]

    responses = [
        SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=embedding)
                for embedding in first_batch
            ]
        ),
        SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=embedding)
                for embedding in second_batch
            ]
        ),
    ]

    with patch.object(
        service.client.models,
        "embed_content",
        side_effect=responses,
    ) as mock_embed:

        result = service.generate_embeddings([
            "Text 1",
            "Text 2",
            "Text 3",
        ])
        expected = [
            pytest.approx(_l2_normalize(embedding))
            for embedding in (first_batch + second_batch)
        ]
    assert result == expected

    # assert result == first_batch + second_batch
    assert mock_embed.call_count == 2