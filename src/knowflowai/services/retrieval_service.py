
from knowflowai.services.embedding_service import EmbeddingService
from knowflowai.services.vector_store_service import VectorStoreService
from knowflowai.schemas.retrieval import (
    RetrievedChunk,
    RetrievalResponse,
)

class RetrievalService:
    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store_service: VectorStoreService,
    ):
        self.embedding_service = embedding_service
        self.vector_store_service = vector_store_service

    
    def retrieve(
        self,
        question: str,
        user_id: str,
        limit: int = 5,
        document_id: str | None = None,
        score_threshold: float | None = None
    ) -> RetrievalResponse:

        if not question or not question.strip():
            raise ValueError("Question cannot be empty")

        if not user_id:
            raise ValueError("User ID cannot be empty")
        if document_id is not None and not document_id.strip():
            raise ValueError("Document ID cannot be empty")
        if score_threshold is not None and not 0 <= score_threshold <= 1:
            raise ValueError("Score threshold must be between 0 and 1")
        if limit <= 0:
            raise ValueError("Limit must be greater than zero")

        query_embedding = self.embedding_service.generate_embedding(
            question
        )

        points = self.vector_store_service.search(
            query_embedding=query_embedding,
            user_id=user_id,
            limit=limit,
            document_id=document_id,
            score_threshold=score_threshold
        )

        retrieved_chunks = [
            RetrievedChunk(
                text=point.payload["text"],
                document_id=point.payload["document_id"],
                chunk_index=point.payload["chunk_index"],
                score=point.score,
            )
            for point in points
        ]

        return RetrievalResponse(
            query=question,
            results=retrieved_chunks,
            total_results=len(retrieved_chunks),
        )

