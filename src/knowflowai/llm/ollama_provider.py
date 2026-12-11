
import time

import ollama

import httpx
class OllamaProvider:

    def __init__(
        self,
        model_name: str,
        base_url: str,
        timeout: float = 60.0,
        max_retries: int = 3,
        retry_initial_delay_seconds: float = 1.0,
    ):
        if timeout <= 0:
            raise ValueError("Timeout must be greater than zero")

        if max_retries < 0:
            raise ValueError("Max retries cannot be negative")

        if retry_initial_delay_seconds < 0:
            raise ValueError("Retry delay cannot be negative")

        self.model_name = model_name
        self.max_retries = max_retries
        self.retry_initial_delay_seconds = retry_initial_delay_seconds

        self.client = ollama.Client(
            host=base_url,
            timeout=timeout,
        )

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        """Determine whether an Ollama failure is temporary."""

        if isinstance(exc, (ConnectionError, httpx.TimeoutException, httpx.ConnectError)):
            return True

        request_error = getattr(ollama, "RequestError", None)

        if request_error and isinstance(exc, request_error):
            return True

        status_code = getattr(exc, "status_code", None)

        return status_code == 429 or (
            isinstance(status_code, int) and status_code >= 500
        )

    def generate(self, prompt: str) -> str:
        """Generate text using Ollama with bounded retries."""

        delay = self.retry_initial_delay_seconds

        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.generate(
                    model=self.model_name,
                    prompt=prompt,
                )
                break

            except Exception as exc:
                if (
                    not self._is_retryable(exc)
                    or attempt == self.max_retries
                ):
                    raise RuntimeError(
                        "Ollama generation failed"
                    ) from exc

                time.sleep(delay)
                delay *= 2

        try:
            result = response["response"].strip()
        except (KeyError, TypeError, AttributeError) as exc:
            raise RuntimeError(
                "Ollama returned an invalid response"
            ) from exc

        if not result:
            raise RuntimeError("Ollama returned an empty response")

        return result
