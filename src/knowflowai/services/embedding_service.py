import math
import time
import re
import ollama
from google import genai
from google.genai import types


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm > 0 else vec


class EmbeddingService:

    def __init__(
        self,
        model_name: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
        batch_size: int = 32,
        provider: str = "ollama",
        api_key: str | None = None,
        dimensions: int = 768,
        max_retries: int = 4,
        retry_initial_delay_seconds: float = 2.0,
        batch_delay_seconds: float = 0.0,
    ):
        if batch_size <= 0:
            raise ValueError("Batch size must be greater than zero")

        if dimensions <= 0:
            raise ValueError("Embedding dimensions must be greater than zero")

        if provider not in {"ollama", "gemini"}:
            raise ValueError(f"Unsupported embedding provider: {provider}")

        self.provider = provider
        self.model_name = model_name
        self.batch_size = batch_size
        self.dimensions = dimensions
        self.max_retries = max_retries
        self.retry_initial_delay_seconds = retry_initial_delay_seconds
        self.batch_delay_seconds = batch_delay_seconds

        if provider == "ollama":
            self.client = ollama.Client(host=base_url)
        else:
            if not api_key:
                raise ValueError("Gemini API key is required")
            self.client = genai.Client(api_key=api_key)

    def _validate_embeddings(
        self,
        embeddings: list[list[float]],
        expected_count: int,
    ) -> None:
        if len(embeddings) != expected_count:
            raise RuntimeError("Unexpected number of embeddings returned")

        if any(
            len(embedding) != self.dimensions
            for embedding in embeddings
        ):
            raise RuntimeError("Unexpected embedding dimensions returned")

    def _generate_gemini_embeddings(
        self,
        texts: list[str],
        task_type: str,
    ) -> list[list[float]]:
        delay = self.retry_initial_delay_seconds
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.models.embed_content(
                    model=self.model_name,
                    contents=texts,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=self.dimensions,
                    ),
                )

                if not response.embeddings:
                    raise RuntimeError("Gemini returned no embeddings")

                embeddings = [
                    _l2_normalize(embedding.values)
                    for embedding in response.embeddings
                ]

                self._validate_embeddings(embeddings, len(texts))
                return embeddings

            except Exception as exc:
                last_exc = exc
                err_lower = str(exc).lower()
                is_transient = (
                    "429" in err_lower
                    or "resource_exhausted" in err_lower
                    or "503" in err_lower
                    or "unavailable" in err_lower
                )
                if not is_transient or attempt == self.max_retries:
                    raise

                match = re.search(r"retry\s+in\s+([0-9.]+)s", err_lower)
                if match:
                    wait_seconds = float(match.group(1)) + 2.0
                elif "429" in err_lower or "resource_exhausted" in err_lower:
                    wait_seconds = 65.0
                else:
                    wait_seconds = delay
                    delay *= 2

                time.sleep(wait_seconds)

        raise RuntimeError("Gemini embedding retries exhausted") from last_exc

    def generate_embedding(self, text: str) -> list[float]:
        """Generate an embedding for a single query."""

        if not text or not text.strip():
            raise ValueError("Text cannot be empty")

        try:
            if self.provider == "gemini":
                return self._generate_gemini_embeddings(
                    texts=[text],
                    task_type="RETRIEVAL_QUERY",
                )[0]

            response = self.client.embed(
                model=self.model_name,
                input=text,
            )

            embeddings = response["embeddings"]

            self._validate_embeddings(embeddings, 1)

            return embeddings[0]

        except Exception as exc:
            raise RuntimeError(
                f"Failed to generate embedding: {exc}"
            ) from exc

    def generate_embeddings(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Generate embeddings for multiple document chunks."""

        if not texts:
            return []

        if any(not text or not text.strip() for text in texts):
            raise ValueError("Texts cannot contain empty values")

        all_embeddings = []

        for batch_idx, start in enumerate(range(0, len(texts), self.batch_size)):
            if batch_idx > 0 and self.batch_delay_seconds > 0:
                time.sleep(self.batch_delay_seconds)

            batch = texts[start:start + self.batch_size]

            try:
                if self.provider == "gemini":
                    embeddings = self._generate_gemini_embeddings(
                        texts=batch,
                        task_type="RETRIEVAL_DOCUMENT",
                    )
                else:
                    response = self.client.embed(
                        model=self.model_name,
                        input=batch,
                    )

                    embeddings = response["embeddings"]

                    self._validate_embeddings(embeddings, len(batch))

                all_embeddings.extend(embeddings)

            except Exception as exc:
                raise RuntimeError(
                    f"Failed to generate embeddings for batch starting at index {start}: {exc}"
                ) from exc

        return all_embeddings