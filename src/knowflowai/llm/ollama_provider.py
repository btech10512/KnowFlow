
import ollama

from knowflowai.llm.base import LLMProvider


class OllamaProvider:

    def __init__(
        self,
        model_name: str,
        base_url: str,
    ):
        self.model_name = model_name
        self.client = ollama.Client(host=base_url)

    def generate(self, prompt: str) -> str:
        """Generate text using the configured Ollama model."""

        try:
            response = self.client.generate(
                model=self.model_name,
                prompt=prompt,
            )
        except Exception as exc:
            raise RuntimeError("Ollama generation failed") from exc

        result = response["response"].strip()

        if not result:
            raise RuntimeError("Ollama returned an empty response")

        return result
