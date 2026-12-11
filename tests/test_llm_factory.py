
from unittest.mock import Mock

import pytest

from knowflowai.llm import factory


def test_get_llm_provider_passes_timeout(monkeypatch):
    mock_provider = Mock()
    provider_factory = Mock(return_value=mock_provider)

    monkeypatch.setattr(factory, "OllamaProvider", provider_factory)
    monkeypatch.setattr(factory.settings, "llm_provider", "ollama")
    monkeypatch.setattr(factory.settings, "llm_model", "qwen2.5:7b")
    monkeypatch.setattr(factory.settings, "llm_max_retries", 3)
    monkeypatch.setattr(
        factory.settings,
        "llm_retry_initial_delay_seconds",
        1.0,
    )
    monkeypatch.setattr(
        factory.settings,
        "llm_base_url",
        "http://localhost:11434",
    )
    monkeypatch.setattr(
        factory.settings,
        "llm_timeout_seconds",
        90.0,
    )

    result = factory.get_llm_provider()

    provider_factory.assert_called_once_with(
        model_name="qwen2.5:7b",
        base_url="http://localhost:11434",
        timeout=90.0,
        max_retries=3,
        retry_initial_delay_seconds=1.0,
    )
    assert result is mock_provider


def test_get_llm_provider_rejects_unsupported_provider(monkeypatch):
    monkeypatch.setattr(factory.settings, "llm_provider", "unsupported")

    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        factory.get_llm_provider()


def test_get_llm_provider_selects_gemini(monkeypatch):
    mock_provider = Mock()
    provider_factory = Mock(return_value=mock_provider)

    monkeypatch.setattr(factory, "GeminiProvider", provider_factory)
    monkeypatch.setattr(factory.settings, "llm_provider", "gemini")
    monkeypatch.setattr(factory.settings, "llm_model", "gemini-4-hydrogen")
    monkeypatch.setattr(factory.settings, "llm_api_key", "test-api-key")

    result = factory.get_llm_provider()

    provider_factory.assert_called_once_with(
        api_key="test-api-key",
        model_name="gemini-4-hydrogen",
        timeout_seconds=120.0
    )
    assert result is mock_provider


def test_get_llm_provider_rejects_gemini_without_api_key(monkeypatch):
    monkeypatch.setattr(factory.settings, "llm_provider", "gemini")
    monkeypatch.setattr(factory.settings, "llm_api_key", None)

    with pytest.raises(ValueError, match="LLM_API_KEY"):
        factory.get_llm_provider()
