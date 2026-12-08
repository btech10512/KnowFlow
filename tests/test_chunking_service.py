
import pytest

from knowflowai.services.chunking_service import ChunkingService


@pytest.fixture
def chunking_service():
    return ChunkingService()


def test_split_short_text(chunking_service):
    text = "Hello KnowFlowAI"

    chunks = chunking_service.split_text(
        text,
        chunk_size=100,
        chunk_overlap=10
    )

    assert len(chunks) == 1
    assert chunks[0] == text


def test_split_text_into_multiple_chunks(chunking_service):
    text = "A" * 2000

    chunks = chunking_service.split_text(
        text,
        chunk_size=1000,
        chunk_overlap=150
    )

    assert len(chunks) == 3
    assert len(chunks[0]) == 1000
    assert len(chunks[1]) == 1000
    assert len(chunks[2]) == 300


def test_chunk_overlap(chunking_service):
    text = "A" * 2000

    chunks = chunking_service.split_text(
        text,
        chunk_size=1000,
        chunk_overlap=150
    )

    assert chunks[0][-150:] == chunks[1][:150]
    assert chunks[1][-150:] == chunks[2][:150]


def test_empty_text(chunking_service):
    chunks = chunking_service.split_text("")

    assert chunks == []


def test_whitespace_text(chunking_service):
    chunks = chunking_service.split_text("   \n  ")

    assert chunks == []


def test_invalid_chunk_size(chunking_service):
    with pytest.raises(ValueError):
        chunking_service.split_text(
            "Hello",
            chunk_size=0
        )


def test_negative_overlap(chunking_service):
    with pytest.raises(ValueError):
        chunking_service.split_text(
            "Hello",
            chunk_size=100,
            chunk_overlap=-1
        )


def test_overlap_greater_than_chunk_size(chunking_service):
    with pytest.raises(ValueError):
        chunking_service.split_text(
            "Hello",
            chunk_size=100,
            chunk_overlap=100
        )


def test_default_chunk_configuration(chunking_service):
    text = "A" * 2000

    chunks = chunking_service.split_text(text)

    assert len(chunks) == 3
    assert len(chunks[0]) == 1000
    assert len(chunks[1]) == 1000
    assert len(chunks[2]) == 300
