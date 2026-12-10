
from unittest.mock import Mock, patch

import pytest

from knowflowai.llm.ollama_provider import OllamaProvider


@patch("knowflowai.llm.ollama_provider.ollama.Client")
def test_provider_initializes_client_with_timeout(mock_client):
    OllamaProvider(
        model_name="qwen2.5:7b",
        base_url="http://localhost:11434",
        timeout=30.0,
    )

    mock_client.assert_called_once_with(
        host="http://localhost:11434",
        timeout=30.0,
    )


def test_provider_rejects_non_positive_timeout():
    with pytest.raises(ValueError, match="Timeout must be greater than zero"):
        OllamaProvider(
            model_name="qwen2.5:7b",
            base_url="http://localhost:11434",
            timeout=0,
        )


@patch("knowflowai.llm.ollama_provider.ollama.Client")
def test_generate_returns_stripped_response(mock_client):
    client = Mock()
    mock_client.return_value = client
    client.generate.return_value = {"response": "  Hello KnowFlowAI!  "}

    provider = OllamaProvider(
        model_name="qwen2.5:7b",
        base_url="http://localhost:11434",
    )

    result = provider.generate("Explain RAG")

    assert result == "Hello KnowFlowAI!"
    client.generate.assert_called_once_with(
        model="qwen2.5:7b",
        prompt="Explain RAG",
    )


@patch("knowflowai.llm.ollama_provider.ollama.Client")
def test_generate_raises_runtime_error_on_provider_failure(mock_client):
    client = Mock()
    mock_client.return_value = client
    client.generate.side_effect = ConnectionError("Connection refused")

    provider = OllamaProvider(
        model_name="qwen2.5:7b",
        base_url="http://localhost:11434",
    )

    with pytest.raises(RuntimeError, match="Ollama generation failed") as exc_info:
        provider.generate("Explain RAG")

    assert isinstance(exc_info.value.__cause__, ConnectionError)


@patch("knowflowai.llm.ollama_provider.ollama.Client")
def test_generate_rejects_empty_response(mock_client):
    client = Mock()
    mock_client.return_value = client
    client.generate.return_value = {"response": "   "}

    provider = OllamaProvider(
        model_name="qwen2.5:7b",
        base_url="http://localhost:11434",
    )

    with pytest.raises(RuntimeError, match="Ollama returned an empty response"):
        provider.generate("Explain RAG")


@pytest.mark.parametrize(
    "malformed_response",
    [
        {},
        {"response": None},
        {"response": 123},
        None,
    ],
)
@patch("knowflowai.llm.ollama_provider.ollama.Client")
def test_generate_rejects_malformed_response(
    mock_client,
    malformed_response,
):
    client = Mock()
    mock_client.return_value = client
    client.generate.return_value = malformed_response

    provider = OllamaProvider(
        model_name="qwen2.5:7b",
        base_url="http://localhost:11434",
    )

    with pytest.raises(
        RuntimeError,
        match="Ollama returned an invalid response",
    ):
        provider.generate("Explain RAG")
