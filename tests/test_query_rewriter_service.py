from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from knowflowai.services.query_rewriter_service import QueryRewriterService


@pytest.fixture
def llm_provider():
    return Mock()


@pytest.fixture
def service(llm_provider):
    return QueryRewriterService(llm_provider=llm_provider)


def test_rewrite_returns_original_query_without_history(service, llm_provider):
    query = "What is RAG?"

    result = service.rewrite(query, [])

    assert result == query
    llm_provider.generate.assert_not_called()


def test_rewrite_rejects_empty_query(service):
    with pytest.raises(ValueError, match="Query cannot be empty"):
        service.rewrite("   ", [])


def test_rewrite_uses_llm_provider(service, llm_provider):
    llm_provider.generate.return_value = "What is retrieval augmented generation?"

    history = [
        SimpleNamespace(sender="user", content="Explain RAG."),
        SimpleNamespace(sender="assistant", content="RAG combines retrieval and generation."),
    ]

    result = service.rewrite("How does it work?", history)

    assert result == "What is retrieval augmented generation?"
    llm_provider.generate.assert_called_once()


def test_rewrite_returns_original_query_for_empty_model_response(
    service,
    llm_provider,
):
    llm_provider.generate.return_value = "   "
    query = "How does it work?"

    history = [
        SimpleNamespace(sender="user", content="Explain RAG."),
    ]

    result = service.rewrite(query, history)

    assert result == query


def test_rewrite_falls_back_when_provider_fails(service, llm_provider):
    llm_provider.generate.side_effect = RuntimeError("LLM unavailable")
    query = "How does it work?"

    history = [
        SimpleNamespace(sender="user", content="Explain RAG."),
    ]

    result = service.rewrite(query, history)

    assert result == query


def test_rewrite_includes_history_and_query_in_prompt(service, llm_provider):
    llm_provider.generate.return_value = "How does retrieval work in RAG?"

    history = [
        SimpleNamespace(sender="user", content="Explain RAG."),
        SimpleNamespace(sender="assistant", content="RAG uses document retrieval."),
    ]

    service.rewrite("How does it work?", history)

    prompt = llm_provider.generate.call_args.args[0]

    assert "Explain RAG." in prompt
    assert "RAG uses document retrieval." in prompt
    assert "How does it work?" in prompt
    assert "Do not answer the question." in prompt