
from unittest.mock import MagicMock, patch

import pytest

from knowflowai.llm.gemini_provider import GeminiProvider


def test_gemini_provider_generates_response():
    with patch("knowflowai.llm.gemini_provider.genai.Client") as mock_client:
        mock_client.return_value.models.generate_content.return_value = (
            MagicMock(text="  Gemini response  ")
        )

        provider = GeminiProvider(api_key="test-api-key")

        result = provider.generate("Explain RAG")

        assert result == "Gemini response"
        mock_client.return_value.models.generate_content.assert_called_once_with(
            model="gemini-4-hydrogen",
            contents="Explain RAG",
        )


def test_gemini_provider_rejects_empty_api_key():
    with pytest.raises(ValueError, match="API key cannot be empty"):
        GeminiProvider(api_key="")


def test_gemini_provider_rejects_empty_prompt():
    with patch("knowflowai.llm.gemini_provider.genai.Client"):
        provider = GeminiProvider(api_key="test-api-key")

        with pytest.raises(ValueError, match="Prompt cannot be empty"):
            provider.generate("  ")


def test_gemini_provider_handles_api_failure():
    with patch("knowflowai.llm.gemini_provider.genai.Client") as mock_client:
        mock_client.return_value.models.generate_content.side_effect = (
            Exception("API unavailable")
        )

        provider = GeminiProvider(api_key="test-api-key")

        with pytest.raises(RuntimeError, match="Gemini generation failed"):
            provider.generate("Explain RAG")


def test_gemini_provider_rejects_empty_response():
    with patch("knowflowai.llm.gemini_provider.genai.Client") as mock_client:
        mock_client.return_value.models.generate_content.return_value = (
            MagicMock(text=None)
        )

        provider = GeminiProvider(api_key="test-api-key")

        with pytest.raises(RuntimeError, match="empty response"):
            provider.generate("Explain RAG")
