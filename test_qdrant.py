
from knowflowai.services.vector_store_service import VectorStoreService
from knowflowai.services.embedding_service import EmbeddingService
from qdrant_client import models
vector_store = VectorStoreService()
embedding_service = EmbeddingService()

texts = [
    "FastAPI is a Python web framework.",
    "Python supports asynchronous programming.",
    "Qdrant is a vector database."
]

embeddings = embedding_service.generate_embeddings(texts)

point_ids = vector_store.store_embeddings(
    texts=texts,
    embeddings=embeddings,
    document_id="document-batch-001",
    user_id="user-123"
)

print("Number of points stored:", len(point_ids))
print("Point IDs:", point_ids)



vector_store.delete_document_vectors(
    document_id="document-batch-001",
    user_id="user-123"
)

remaining = vector_store.client.count(
    collection_name=vector_store.COLLECTION_NAME,
    count_filter=models.Filter(
        must=[
            models.FieldCondition(
                key="document_id",
                match=models.MatchValue(value="document-batch-001")
            ),
            models.FieldCondition(
                key="user_id",
                match=models.MatchValue(value="user-123")
            )
        ]
    ),
    exact=True
)

print("Remaining vectors:", remaining.count)