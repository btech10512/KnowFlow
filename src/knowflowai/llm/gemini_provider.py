
from google import genai
from google.genai import types

from knowflowai.llm.base import LLMProvider


class GeminiProvider:
    """LLM provider using Google's Gemini API."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-4-hydrogen",
        timeout_seconds: float = 60.0,
    ):
        if not api_key or not api_key.strip():
            raise ValueError("Gemini API key cannot be empty")

        if timeout_seconds <= 0:
            raise ValueError("Timeout must be greater than zero")

        self.model_name = model_name
        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=int(timeout_seconds * 1000)
            ),
        )

    def generate(self, prompt: str) -> str:
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
            )
        except Exception as exc:
            raise RuntimeError("Gemini generation failed") from exc

        result = response.text

        if not result or not result.strip():
            raise RuntimeError("Gemini returned an empty response")

        return result.strip()
