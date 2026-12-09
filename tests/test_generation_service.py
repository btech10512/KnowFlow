
from unittest.mock import patch

import pytest

from knowflowai.schemas.generation import GenerationRequest
from knowflowai.services.generation_service import GenerationService


@pytest.fixture
def generation_service():
    return GenerationService()


@pytest.fixture
def generation_request():
    return GenerationRequest(
        query="Which technologies does KnowFlowAI use?",
        context="KnowFlowAI uses FastAPI, Ollama, and Qdrant.",
    )


@patch("knowflowai.services.generation_service.ollama.generate")
def test_generate_success(
    mock_generate,
    generation_service,
    generation_request,
):
    mock_generate.return_value = {
        "response": "KnowFlowAI uses FastAPI, Ollama, and Qdrant."
    }

    result = generation_service.generate(generation_request)

    assert result.query == generation_request.query
    assert result.answer == (
        "KnowFlowAI uses FastAPI, Ollama, and Qdrant."
    )

    mock_generate.assert_called_once()


@patch("knowflowai.services.generation_service.ollama.generate")
def test_generate_uses_configured_model(
    mock_generate,
    generation_request,
):
    service = GenerationService(model_name="custom-model")

    mock_generate.return_value = {"response": "Test answer"}

    service.generate(generation_request)

    assert mock_generate.call_args.kwargs["model"] == "custom-model"


@patch("knowflowai.services.generation_service.ollama.generate")
def test_generate_rejects_empty_model_response(
    mock_generate,
    generation_service,
    generation_request,
):
    mock_generate.return_value = {"response": "   "}

    with pytest.raises(RuntimeError, match="The model returned an empty response"):
        generation_service.generate(generation_request)


@patch("knowflowai.services.generation_service.ollama.generate")
def test_generate_handles_ollama_failure(
    mock_generate,
    generation_service,
    generation_request,
):
    mock_generate.side_effect = Exception("Ollama unavailable")

    with pytest.raises(RuntimeError, match="Failed to generate answer"):
        generation_service.generate(generation_request)


@patch("knowflowai.services.generation_service.ollama.generate")
def test_generate_rejects_empty_context(
    mock_generate,
    generation_service,
):
    request = GenerationRequest(
        query="What is FastAPI?",
        context="   ",
    )

    with pytest.raises(ValueError, match="Context cannot be empty"):
        generation_service.generate(request)

    mock_generate.assert_not_called()


@patch("knowflowai.services.generation_service.ollama.generate")
def test_generate_rejects_empty_query(
    mock_generate,
    generation_service,
):
    # Bypass Pydantic validation to test service-level validation.
    request = GenerationRequest.model_construct(
        query="   ",
        context="FastAPI is a Python framework.",
    )

    # with pytest.raises(ValueError, match="Query cannot be empty"):
    #     generation_service.generate(request)
    with pytest.raises(
        ValueError,
        match="Query cannot be empty",
    ):
        generation_service.generate(request)
    mock_generate.assert_not_called()

