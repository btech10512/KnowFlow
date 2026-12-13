from qdrant_client import QdrantClient, models
import uuid
# client = QdrantClient(path="./knowflowai_qdrant")

from knowflowai.exceptions.vector_store_exceptions import VectorStoreError


class VectorStoreService:

    # COLLECTION_NAME = "knowflowai_chunks"
    DEFAULT_VECTOR_SIZE = 768

    def __init__(
            self, 
            storage_path: str = "./knowflowai_qdrant", 
            vector_size: int = DEFAULT_VECTOR_SIZE,
            collection_name: str = "knowflowai_chunks"
    ):
        if vector_size <= 0:
            raise ValueError("Vector size must be greater than zero")
        if not collection_name or not collection_name.strip():
            raise ValueError("Collection name cannot be empty")
        self.VECTOR_SIZE = vector_size
        self.COLLECTION_NAME = collection_name.strip()
        try:
            self.client = QdrantClient(path=storage_path)
            self._create_collection()
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(
                "Failed to initialize Qdrant"
            ) from exc

    def _create_collection(self) -> None:
        collections = self._execute(
            self.client.get_collections
        ).collections

        collection_exists = any(
            collection.name == self.COLLECTION_NAME
            for collection in collections
        )

        if not collection_exists:
            self._execute(
                self.client.create_collection,
                collection_name=self.COLLECTION_NAME,
                vectors_config=models.VectorParams(
                    size=self.VECTOR_SIZE,
                    distance=models.Distance.COSINE,
                ),
            )

        self.health_check()

    
    def store_embedding(
        self,
        text: str,
        embedding: list[float],
        document_id: str,
        user_id: str,
        chunk_index: int
    ) -> str:

        if not text or not text.strip():
            raise ValueError("Text cannot be empty")

        if len(embedding) != self.VECTOR_SIZE:
            raise ValueError(f"Embedding must have {self.VECTOR_SIZE} dimensions")

        if not document_id:
            raise ValueError("Document ID cannot be empty")

        if not user_id:
            raise ValueError("User ID cannot be empty")

        if chunk_index < 0:
            raise ValueError("Chunk index cannot be negative")

        point_id = str(uuid.uuid4())

        point = models.PointStruct(
            id=point_id,
            vector=embedding,
            payload={
                "text": text,
                "document_id": document_id,
                "user_id": user_id,
                "chunk_index": chunk_index
            }
        )

        self._execute(
            self.client.upsert,
            collection_name=self.COLLECTION_NAME,
            points=[point]
        )

        return point_id


    
    def get_point(self, point_id: str):
        """Retrieve a stored point by its ID."""

        result = self._execute(
            self.client.retrieve,
            collection_name=self.COLLECTION_NAME,
            ids=[point_id],
            with_payload=True,
            with_vectors=True
        )

        return result[0] if result else None



    def search(
        self,
        query_embedding: list[float],
        user_id: str,
        limit: int = 5,
        document_id: str | None = None,
        score_threshold: float | None = None
    ):
        """Search for semantically similar chunks belonging to a user."""
        if len(query_embedding) != self.VECTOR_SIZE:
            raise ValueError(f"Query embedding must have {self.VECTOR_SIZE} dimensions")

        if not user_id:
            raise ValueError("User ID cannot be empty")

        if limit <= 0:
            raise ValueError("Limit must be greater than zero")
        if score_threshold is not None and not 0 <= score_threshold <= 1:
            raise ValueError("Score threshold must be between 0 and 1")
        filters = [
            models.FieldCondition(
                key="user_id",
                match=models.MatchValue(value=user_id),
            )
        ]
        if document_id is not None:
            if not document_id:
                raise ValueError("Document ID cannot be empty")

            filters.append(
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=document_id),
                )
            )
        results = self._execute(
            self.client.query_points,
            collection_name=self.COLLECTION_NAME,
            query=query_embedding,
            query_filter=models.Filter(must=filters),
            limit=limit,
            score_threshold=score_threshold,
            with_payload=True
        )

        return results.points


    
    def store_embeddings(
        self,
        texts: list[str],
        embeddings: list[list[float]],
        document_id: str,
        user_id: str
    ) -> list[str]:
        """Store multiple document chunks and their embeddings."""

        if len(texts) != len(embeddings):
            raise ValueError(
                "Number of texts must match number of embeddings"
            )

        if not document_id:
            raise ValueError("Document ID cannot be empty")

        if not user_id:
            raise ValueError("User ID cannot be empty")

        if not texts:
            return []

        points = []
        point_ids = []

        for chunk_index, (text, embedding) in enumerate(
            zip(texts, embeddings)
        ):

            if not text or not text.strip():
                raise ValueError("Chunk text cannot be empty")

            if len(embedding) != self.VECTOR_SIZE:
                raise ValueError(
                    f"Embedding must have {self.VECTOR_SIZE} dimensions"
                )

            point_id = str(uuid.uuid4())
            point_ids.append(point_id)

            point = models.PointStruct(
                id=point_id,
                vector=embedding,
                payload={
                    "text": text,
                    "document_id": document_id,
                    "user_id": user_id,
                    "chunk_index": chunk_index
                }
            )
            points.append(point)

        self._execute(
            self.client.upsert,
            collection_name=self.COLLECTION_NAME,
            points=points  
        )
        
        return point_ids



    def delete_document_vectors(
        self,
        document_id: str,
        user_id: str
    ) -> None:
        """Delete all vectors belonging to a user's document."""

        if not document_id:
            raise ValueError("Document ID cannot be empty")

        if not user_id:
            raise ValueError("User ID cannot be empty")
        self._execute(
            self.client.delete,
            collection_name=self.COLLECTION_NAME,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_id",
                            match=models.MatchValue(value=document_id)
                        ),
                        models.FieldCondition(
                            key="user_id",
                            match=models.MatchValue(value=user_id)                            )
                    ]
                )
            ),
            wait=True
        )

    def _execute(self, operation, *args, **kwargs):
        try:
            return operation(*args, **kwargs)
        except Exception as exc:
            raise VectorStoreError(
                "Qdrant operation failed"
            ) from exc

    def health_check(self) -> bool:
        try:
            collection = self._execute(
                self.client.get_collection,
                collection_name=self.COLLECTION_NAME,
            )
        except VectorStoreError as exc:
            raise VectorStoreError(
                "Qdrant health check failed"
            ) from exc

        try:
            vectors = collection.config.params.vectors

            if not isinstance(vectors, models.VectorParams):
                raise VectorStoreError(
                    "Qdrant collection has an incompatible vector configuration"
                )

            if vectors.size != self.VECTOR_SIZE:
                raise VectorStoreError(
                    "Qdrant collection has an incompatible vector dimension"
                )

            if vectors.distance != models.Distance.COSINE:
                raise VectorStoreError(
                    "Qdrant collection has an incompatible distance metric"
                )

            return True

        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(
                "Qdrant health check failed"
            ) from exc



                
