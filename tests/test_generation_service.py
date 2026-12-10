
from unittest.mock import Mock

import pytest

from knowflowai.schemas.generation import (
    GenerationRequest,
    ConversationHistoryMessage,
)
from knowflowai.services.generation_service import GenerationService


@pytest.fixture
def llm_provider():
    return Mock()


@pytest.fixture
def generation_service(llm_provider):
    return GenerationService(llm_provider=llm_provider)


@pytest.fixture
def generation_request():
    return GenerationRequest(
        query="Which technologies does KnowFlowAI use?",
        context="KnowFlowAI uses FastAPI, Ollama, and Qdrant.",
    )


def test_generate_success(
    generation_service,
    generation_request,
    llm_provider,
):
    llm_provider.generate.return_value = (
        "KnowFlowAI uses FastAPI, Ollama, and Qdrant."
    )

    result = generation_service.generate(generation_request)

    assert result.query == generation_request.query
    assert result.answer == (
        "KnowFlowAI uses FastAPI, Ollama, and Qdrant."
    )

    llm_provider.generate.assert_called_once()


def test_generate_uses_injected_provider(
    generation_request,
    llm_provider,
):
    service = GenerationService(llm_provider=llm_provider)

    llm_provider.generate.return_value = "Test answer"

    result = service.generate(generation_request)

    assert result.answer == "Test answer"
    llm_provider.generate.assert_called_once()


def test_generate_rejects_empty_model_response(
    generation_service,
    generation_request,
    llm_provider,
):
    llm_provider.generate.return_value = "   "

    with pytest.raises(
        RuntimeError,
        match="The model returned an empty response",
    ):
        generation_service.generate(generation_request)


def test_generate_propagates_provider_failure(
    generation_service,
    generation_request,
    llm_provider,
):
    llm_provider.generate.side_effect = RuntimeError(
        "LLM provider unavailable"
    )

    with pytest.raises(
        RuntimeError,
        match="LLM provider unavailable",
    ):
        generation_service.generate(generation_request)


def test_generate_rejects_empty_context(
    generation_service,
    llm_provider,
):
    request = GenerationRequest(
        query="What is FastAPI?",
        context="   ",
    )

    with pytest.raises(
        ValueError,
        match="Context cannot be empty",
    ):
        generation_service.generate(request)

    llm_provider.generate.assert_not_called()


def test_generate_rejects_empty_query(
    generation_service,
    llm_provider,
):
    request = GenerationRequest.model_construct(
        query="   ",
        context="FastAPI is a Python framework.",
        conversation_history=[],
    )

    with pytest.raises(
        ValueError,
        match="Query cannot be empty",
    ):
        generation_service.generate(request)

    llm_provider.generate.assert_not_called()


def test_generate_includes_conversation_history(
    generation_service,
    llm_provider,
):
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

    llm_provider.generate.return_value = (
        "It provides API documentation."
    )

    generation_service.generate(request)

    prompt = llm_provider.generate.call_args.args[0]

    assert "User: What is FastAPI?" in prompt
    assert "Assistant: FastAPI is a Python web framework." in prompt
    assert "What are its benefits?" in prompt


def test_generate_without_history_uses_empty_history_message(
    generation_service,
    generation_request,
    llm_provider,
):
    llm_provider.generate.return_value = "Test answer"

    generation_service.generate(generation_request)

    prompt = llm_provider.generate.call_args.args[0]

    assert "No previous conversation." in prompt
