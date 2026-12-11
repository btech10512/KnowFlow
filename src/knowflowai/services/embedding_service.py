
import ollama


class EmbeddingService:

    def __init__(
        self,
        model_name: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
        batch_size: int = 32,
    ):
        if batch_size <= 0:
            raise ValueError("Batch size must be greater than zero")
        self.model_name = model_name
        self.client = ollama.Client(host=base_url)
        self.batch_size = batch_size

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
        """Generate embeddings for multiple texts in batches."""

        if not texts:
            return []

        if any(not text or not text.strip() for text in texts):
            raise ValueError("Texts cannot contain empty values")
        all_embeddings = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            try:
                response = self.client.embed(
                    model=self.model_name,
                    input=batch,
                )
                embeddings = response["embeddings"]
                if len(embeddings) != len(batch):
                    raise RuntimeError("Unexpected number of embeddings returned")
                all_embeddings.extend(embeddings)

            except Exception as exc:
                raise RuntimeError(
                    "Failed to generate embeddings for batch "
                    f"starting at index {start}"
                ) from exc
        return all_embeddings
