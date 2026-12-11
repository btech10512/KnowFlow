import httpx
from unittest.mock import Mock, patch

import pytest

from knowflowai.llm.ollama_provider import OllamaProvider
import ollama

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



@patch("knowflowai.llm.ollama_provider.time.sleep")
@patch("knowflowai.llm.ollama_provider.ollama.Client")
def test_generate_retries_after_connection_failure(
    mock_client,
    mock_sleep,
):
    client = Mock()
    mock_client.return_value = client

    client.generate.side_effect = [
        ConnectionError("Connection refused"),
        ConnectionError("Connection refused"),
        {"response": "Success"},
    ]

    provider = OllamaProvider(
        model_name="qwen2.5:7b",
        base_url="http://localhost:11434",
        max_retries=3,
        retry_initial_delay_seconds=1.0,
    )

    result = provider.generate("Explain RAG")

    assert result == "Success"
    assert client.generate.call_count == 3

    assert [call.args[0] for call in mock_sleep.call_args_list] == [
        1.0,
        2.0,
    ]


@patch("knowflowai.llm.ollama_provider.time.sleep")
@patch("knowflowai.llm.ollama_provider.ollama.Client")
def test_generate_raises_after_retries_exhausted(
    mock_client,
    mock_sleep,
):
    client = Mock()
    mock_client.return_value = client

    client.generate.side_effect = ConnectionError(
        "Connection refused"
    )

    provider = OllamaProvider(
        model_name="qwen2.5:7b",
        base_url="http://localhost:11434",
        max_retries=2,
        retry_initial_delay_seconds=1.0,
    )

    with pytest.raises(
        RuntimeError,
        match="Ollama generation failed",
    ) as exc_info:
        provider.generate("Explain RAG")

    assert isinstance(exc_info.value.__cause__, ConnectionError)
    assert client.generate.call_count == 3
    assert mock_sleep.call_count == 2


@patch("knowflowai.llm.ollama_provider.time.sleep")
@patch("knowflowai.llm.ollama_provider.ollama.Client")
def test_generate_does_not_retry_non_retryable_error(
    mock_client,
    mock_sleep,
):
    client = Mock()
    mock_client.return_value = client

    error = RuntimeError("Permanent failure")
    error.status_code = 400

    client.generate.side_effect = error

    provider = OllamaProvider(
        model_name="qwen2.5:7b",
        base_url="http://localhost:11434",
        max_retries=3,
    )

    with pytest.raises(
        RuntimeError,
        match="Ollama generation failed",
    ):
        provider.generate("Explain RAG")

    assert client.generate.call_count == 1
    mock_sleep.assert_not_called()


def test_provider_rejects_negative_retries():
    with pytest.raises(ValueError, match="Max retries"):
        OllamaProvider(
            model_name="qwen2.5:7b",
            base_url="http://localhost:11434",
            max_retries=-1,
        )


def test_provider_rejects_negative_retry_delay():
    with pytest.raises(ValueError, match="Retry delay"):
        OllamaProvider(
            model_name="qwen2.5:7b",
            base_url="http://localhost:11434",
            retry_initial_delay_seconds=-1,
        )



@pytest.mark.parametrize(
    "timeout_error",
    [
        httpx.ReadTimeout("Read timed out"),
        httpx.ConnectTimeout("Connection timed out"),
    ],
)
@patch("knowflowai.llm.ollama_provider.time.sleep")
@patch("knowflowai.llm.ollama_provider.ollama.Client")
def test_generate_retries_after_httpx_timeout(
    mock_client,
    mock_sleep,
    timeout_error,
):
    client = Mock()
    mock_client.return_value = client

    client.generate.side_effect = [
        timeout_error,
        {"response": "Success"},
    ]

    provider = OllamaProvider(
        model_name="qwen2.5:7b",
        base_url="http://localhost:11434",
        max_retries=3,
        retry_initial_delay_seconds=1.0,
    )

    result = provider.generate("Explain RAG")

    assert result == "Success"
    assert client.generate.call_count == 2
    mock_sleep.assert_called_once_with(1.0)
