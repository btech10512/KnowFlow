
import pytest

from knowflowai.services.vector_store_service import VectorStoreService

from knowflowai.exceptions.vector_store_exceptions import VectorStoreError

@pytest.fixture
def vector_store(tmp_path):
    service = VectorStoreService(
        storage_path=str(tmp_path / "qdrant_test")
    )

    yield service

    service.client.close()


def test_collection_initialization(vector_store):
    collections = vector_store.client.get_collections().collections

    names = [collection.name for collection in collections]

    assert vector_store.COLLECTION_NAME in names


def test_store_and_retrieve_embedding(vector_store):
    embedding = [0.1] * 768

    point_id = vector_store.store_embedding(
        text="FastAPI is a Python framework",
        embedding=embedding,
        document_id="doc-1",
        user_id="user-1",
        chunk_index=0
    )

    point = vector_store.get_point(point_id)

    assert point is not None
    assert point.payload["text"] == "FastAPI is a Python framework"
    assert point.payload["document_id"] == "doc-1"
    assert point.payload["user_id"] == "user-1"
    assert len(point.vector) == 768


def test_batch_insertion(vector_store):
    texts = ["FastAPI", "Python", "Qdrant"]
    embeddings = [
        [0.1] * 768,
        [0.2] * 768,
        [0.3] * 768
    ]

    point_ids = vector_store.store_embeddings(
        texts=texts,
        embeddings=embeddings,
        document_id="doc-1",
        user_id="user-1"
    )

    assert len(point_ids) == 3

    points = vector_store.client.retrieve(
        collection_name=vector_store.COLLECTION_NAME,
        ids=point_ids,
        with_payload=True
    )

    assert len(points) == 3


def test_batch_insertion_mismatched_lengths(vector_store):
    with pytest.raises(ValueError):
        vector_store.store_embeddings(
            texts=["FastAPI", "Python"],
            embeddings=[[0.1] * 768],
            document_id="doc-1",
            user_id="user-1"
        )


def test_search_returns_matching_user_points(vector_store):
    embedding = [0.1] * 768

    vector_store.store_embedding(
        text="FastAPI framework",
        embedding=embedding,
        document_id="doc-1",
        user_id="user-1",
        chunk_index=0
    )

    results = vector_store.search(
        query_embedding=embedding,
        user_id="user-1"
    )

    assert len(results) == 1
    assert results[0].payload["text"] == "FastAPI framework"


def test_search_enforces_user_isolation(vector_store):
    embedding = [0.1] * 768

    vector_store.store_embedding(
        text="Private document",
        embedding=embedding,
        document_id="doc-1",
        user_id="user-1",
        chunk_index=0
    )

    results = vector_store.search(
        query_embedding=embedding,
        user_id="user-2"
    )

    assert results == []


def test_delete_document_vectors(vector_store):
    embedding = [0.1] * 768

    vector_store.store_embeddings(
        texts=["Chunk 1", "Chunk 2"],
        embeddings=[embedding, embedding],
        document_id="doc-1",
        user_id="user-1"
    )

    vector_store.delete_document_vectors(
        document_id="doc-1",
        user_id="user-1"
    )

    remaining = vector_store.client.count(
        collection_name=vector_store.COLLECTION_NAME,
        exact=True
    )

    assert remaining.count == 0


def test_delete_does_not_affect_another_user(vector_store):
    embedding = [0.1] * 768

    vector_store.store_embedding(
        text="User 1 chunk",
        embedding=embedding,
        document_id="doc-1",
        user_id="user-1",
        chunk_index=0
    )

    vector_store.store_embedding(
        text="User 2 chunk",
        embedding=embedding,
        document_id="doc-1",
        user_id="user-2",
        chunk_index=0
    )

    vector_store.delete_document_vectors(
        document_id="doc-1",
        user_id="user-1"
    )

    remaining = vector_store.client.count(
        collection_name=vector_store.COLLECTION_NAME,
        exact=True
    )

    assert remaining.count == 1


def test_store_embedding_rejects_empty_text(vector_store):
    with pytest.raises(ValueError, match="Text cannot be empty"):
        vector_store.store_embedding(
            text=" ",
            embedding=[0.1] * 768,
            document_id="doc-1",
            user_id="user-1",
            chunk_index=0
        )


def test_store_embedding_rejects_wrong_vector_dimension(vector_store):
    with pytest.raises(ValueError, match="768 dimensions"):
        vector_store.store_embedding(
            text="FastAPI is a Python framework",
            embedding=[0.1] * 100,
            document_id="doc-1",
            user_id="user-1",
            chunk_index=0
        )


def test_store_embedding_rejects_empty_document_id(vector_store):
    with pytest.raises(ValueError, match="Document ID cannot be empty"):
        vector_store.store_embedding(
            text="Some text",
            embedding=[0.1] * 768,
            document_id="",
            user_id="user-1",
            chunk_index=0
        )


def test_store_embedding_rejects_empty_user_id(vector_store):
    with pytest.raises(ValueError, match="User ID cannot be empty"):
        vector_store.store_embedding(
            text="Some text",
            embedding=[0.1] * 768,
            document_id="doc-1",
            user_id="",
            chunk_index=0
        )

def test_search_without_document_id(vector_store):
    service = vector_store

    embedding = [0.1] * 768

    service.store_embedding(
        text="FastAPI documentation",
        embedding=embedding,
        document_id="doc-1",
        user_id="user-1",
        chunk_index=0,
    )

    service.store_embedding(
        text="Qdrant documentation",
        embedding=embedding,
        document_id="doc-2",
        user_id="user-1",
        chunk_index=0,
    )

    results = service.search(
        query_embedding=embedding,
        user_id="user-1",
    )

    assert len(results) == 2

def test_search_with_document_id(vector_store):
    service = vector_store

    embedding = [0.1] * 768

    service.store_embedding(
        text="FastAPI documentation",
        embedding=embedding,
        document_id="doc-1",
        user_id="user-1",
        chunk_index=0,
    )

    service.store_embedding(
        text="Qdrant documentation",
        embedding=embedding,
        document_id="doc-2",
        user_id="user-1",
        chunk_index=0,
    )

    results = service.search(
        query_embedding=embedding,
        user_id="user-1",
        document_id="doc-1",
    )

    assert len(results) == 1
    assert results[0].payload["document_id"] == "doc-1"

def test_search_rejects_empty_document_id(vector_store):
    service = vector_store

    with pytest.raises(ValueError, match="Document ID cannot be empty"):
        service.search(
            query_embedding=[0.1] * 768,
            user_id="user-1",
            document_id="",
        )

def test_search_with_score_threshold(vector_store):
    service = vector_store

    service.store_embedding(
        text="FastAPI is a Python web framework.",
        embedding=[0.1] * 768,
        document_id="doc-1",
        user_id="user-1",
        chunk_index=0,
    )

    service.store_embedding(
        text="Python is a programming language.",
        embedding=[0.2] * 768,
        document_id="doc-1",
        user_id="user-1",
        chunk_index=1,
    )

    results = service.search(
        query_embedding=[0.1] * 768,
        user_id="user-1",
        score_threshold=0.9,
    )

    assert all(point.score >= 0.9 for point in results)

def test_search_without_score_threshold(vector_store):
    service = vector_store

    service.store_embedding(
        text="FastAPI is a Python web framework.",
        embedding=[0.1] * 768,
        document_id="doc-1",
        user_id="user-1",
        chunk_index=0,
    )

    results = service.search(
        query_embedding=[0.1] * 768,
        user_id="user-1",
    )

    assert len(results) == 1

def test_search_rejects_invalid_score_threshold(vector_store):
    service = vector_store

    with pytest.raises(
        ValueError,
        match="Score threshold must be between 0 and 1",
    ):
        service.search(
            query_embedding=[0.1] * 768,
            user_id="user-1",
            score_threshold=1.5,
        )

def test_health_check_success(vector_store):
    assert vector_store.health_check() is True


def test_health_check_failure(vector_store, monkeypatch):
    def raise_error(*args, **kwargs):
        raise RuntimeError("Qdrant unavailable")

    monkeypatch.setattr(
        vector_store.client,
        "get_collection",
        raise_error,
    )

    from knowflowai.exceptions.vector_store_exceptions import VectorStoreError

    with pytest.raises(VectorStoreError, match="health check failed"):
        vector_store.health_check()


def test_upsert_failure_is_wrapped(vector_store, monkeypatch):
    def raise_error(*args, **kwargs):
        raise RuntimeError("Qdrant unavailable")

    monkeypatch.setattr(
        vector_store.client,
        "upsert",
        raise_error,
    )

    from knowflowai.exceptions.vector_store_exceptions import VectorStoreError

    with pytest.raises(VectorStoreError, match="Qdrant operation failed"):
        vector_store.store_embedding(
            text="FastAPI documentation",
            embedding=[0.1] * 768,
            document_id="doc-1",
            user_id="user-1",
            chunk_index=0,
        )


def test_get_point_failure_is_wrapped(vector_store, monkeypatch):
    def raise_error(*args, **kwargs):
        raise RuntimeError("Qdrant unavailable")

    monkeypatch.setattr(vector_store.client, "retrieve", raise_error)

    with pytest.raises(VectorStoreError, match="Qdrant operation failed"):
        vector_store.get_point("point-1")


def test_search_failure_is_wrapped(vector_store, monkeypatch):
    def raise_error(*args, **kwargs):
        raise RuntimeError("Qdrant unavailable")

    monkeypatch.setattr(vector_store.client, "query_points", raise_error)

    with pytest.raises(VectorStoreError, match="Qdrant operation failed"):
        vector_store.search(
            query_embedding=[0.1] * 768,
            user_id="user-1",
        )


def test_batch_upsert_failure_is_wrapped(vector_store, monkeypatch):
    def raise_error(*args, **kwargs):
        raise RuntimeError("Qdrant unavailable")

    monkeypatch.setattr(vector_store.client, "upsert", raise_error)

    with pytest.raises(VectorStoreError, match="Qdrant operation failed"):
        vector_store.store_embeddings(
            texts=["FastAPI", "Python"],
            embeddings=[[0.1] * 768, [0.2] * 768],
            document_id="doc-1",
            user_id="user-1",
        )


def test_delete_failure_is_wrapped(vector_store, monkeypatch):
    def raise_error(*args, **kwargs):
        raise RuntimeError("Qdrant unavailable")

    monkeypatch.setattr(vector_store.client, "delete", raise_error)

    with pytest.raises(VectorStoreError, match="Qdrant operation failed"):
        vector_store.delete_document_vectors(
            document_id="doc-1",
            user_id="user-1",
        )

def test_vector_store_supports_custom_vector_size(tmp_path):
    service = VectorStoreService(
        storage_path=str(tmp_path),
        vector_size=3,
    )

    assert service.VECTOR_SIZE == 3
    assert service.health_check() is True

    point_id = service.store_embedding(
        text="Test custom dimensions",
        embedding=[0.1, 0.2, 0.3],
        document_id="doc-1",
        user_id="user-1",
        chunk_index=0,
    )

    assert service.get_point(point_id) is not None