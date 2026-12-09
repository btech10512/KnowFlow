
from unittest.mock import patch

import pytest

from knowflowai.schemas.generation import GenerationRequest, ConversationHistoryMessage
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


def test_generate_success(
    generation_service,
    generation_request,
):
    with patch.object(
        generation_service.client,
        "generate",
    ) as mock_generate:

        mock_generate.return_value = {
            "response": "KnowFlowAI uses FastAPI, Ollama, and Qdrant."
        }

        result = generation_service.generate(generation_request)

    assert result.query == generation_request.query
    assert result.answer == (
        "KnowFlowAI uses FastAPI, Ollama, and Qdrant."
    )

    mock_generate.assert_called_once()


def test_generate_uses_configured_model(generation_request):
    service = GenerationService(model_name="custom-model")

    with patch.object(service.client, "generate") as mock_generate:
        mock_generate.return_value = {"response": "Test answer"}

        service.generate(generation_request)

    assert mock_generate.call_args.kwargs["model"] == "custom-model"


def test_generate_rejects_empty_model_response(
    generation_service,
    generation_request,
):
    with patch.object(
        generation_service.client,
        "generate",
    ) as mock_generate:

        mock_generate.return_value = {"response": "   "}

        with pytest.raises(
            RuntimeError,
            match="The model returned an empty response",
        ):
            generation_service.generate(generation_request)


def test_generate_handles_ollama_failure(
    generation_service,
    generation_request,
):
    with patch.object(
        generation_service.client,
        "generate",
    ) as mock_generate:

        mock_generate.side_effect = Exception("Ollama unavailable")

        with pytest.raises(
            RuntimeError,
            match="Failed to generate answer",
        ):
            generation_service.generate(generation_request)


def test_generate_rejects_empty_context(generation_service):
    request = GenerationRequest(
        query="What is FastAPI?",
        context="   ",
    )

    with patch.object(
        generation_service.client,
        "generate",
    ) as mock_generate:

        with pytest.raises(
            ValueError,
            match="Context cannot be empty",
        ):
            generation_service.generate(request)

        mock_generate.assert_not_called()


def test_generate_rejects_empty_query(generation_service):
    # Bypass Pydantic validation to test service-level validation.
    request = GenerationRequest.model_construct(
        query="   ",
        context="FastAPI is a Python framework.",
    )

    with patch.object(
        generation_service.client,
        "generate",
    ) as mock_generate:

        with pytest.raises(
            ValueError,
            match="Query cannot be empty",
        ):
            generation_service.generate(request)

        mock_generate.assert_not_called()


def test_generate_includes_conversation_history(generation_service):
    request = GenerationRequest(
        query="What are its benefits?",
        context="FastAPI provides automatic API documentation.",
        conversation_history=[
            ConversationHistoryMessage(
                sender="user",
                content="What is FastAPI?",
            ),
            ConversationHistoryMessage(
                sender="assistant",
                content="FastAPI is a Python web framework.",
            ),
        ],
    )

    with patch.object(
        generation_service.client,
        "generate",
    ) as mock_generate:

        mock_generate.return_value = {"response": "It provides API documentation."}

        generation_service.generate(request)

    prompt = mock_generate.call_args.kwargs["prompt"]

    assert "User: What is FastAPI?" in prompt
    assert "Assistant: FastAPI is a Python web framework." in prompt
    assert "What are its benefits?" in prompt


def test_generate_without_history_uses_empty_history_message(
    generation_service,
    generation_request,
):
    with patch.object(
        generation_service.client,
        "generate",
    ) as mock_generate:

        mock_generate.return_value = {"response": "Test answer"}

        generation_service.generate(generation_request)

    prompt = mock_generate.call_args.kwargs["prompt"]

    assert "No previous conversation." in prompt