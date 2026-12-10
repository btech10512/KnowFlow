
import ollama


class OllamaProvider:

    def __init__(
        self,
        model_name: str,
        base_url: str,
        timeout: float = 60.0,
    ):
        if timeout <= 0:
            raise ValueError("Timeout must be greater than zero")

        self.model_name = model_name
        self.client = ollama.Client(
            host=base_url,
            timeout=timeout,
        )

    def generate(self, prompt: str) -> str:
        """Generate text using the configured Ollama model."""

        try:
            response = self.client.generate(
                model=self.model_name,
                prompt=prompt,
            )
        except Exception as exc:
            raise RuntimeError("Ollama generation failed") from exc

        try:
            result = response["response"].strip()
        except (KeyError, TypeError, AttributeError) as exc:
            raise RuntimeError(
                "Ollama returned an invalid response"
            ) from exc

        if not result:
            raise RuntimeError("Ollama returned an empty response")

        return result
