from knowflowai.services.embedding_service import EmbeddingService

service = EmbeddingService()

embedding = service.generate_embedding(
    "FastAPI is a Python web framework."
)

print("Embedding dimensions:", len(embedding))
print("First 5 values:", embedding[:5])