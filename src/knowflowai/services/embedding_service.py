
import ollama


class EmbeddingService:

    def __init__(
        self,
        model_name: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
    ):
        self.model_name = model_name
        self.client = ollama.Client(host=base_url)

    def generate_embedding(self, text: str) -> list[float]:
        """Generate an embedding for a single text."""

        if not text or not text.strip():
            raise ValueError("Text cannot be empty")

        try:
            response = self.client.embed(
                model=self.model_name,
                input=text,
            )
            return response["embeddings"][0]

        except Exception as exc:
            raise RuntimeError(
                "Failed to generate embedding"
            ) from exc

    def generate_embeddings(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Generate embeddings for multiple texts."""

        if not texts:
            return []

        if any(not text or not text.strip() for text in texts):
            raise ValueError("Texts cannot contain empty values")

        try:
            response = self.client.embed(
                model=self.model_name,
                input=texts,
            )
            return response["embeddings"]

        except Exception as exc:
            raise RuntimeError(
                "Failed to generate embeddings"
            ) from exc
