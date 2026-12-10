import uuid
from knowflowai.schemas.evaluation import (
    ChunkEvaluation,
    RetrievalEvaluationResponse,
)
import json
import re
import pytest
import pytest_asyncio
from knowflowai.llm.factory import get_llm_provider
from knowflowai.services.query_rewriter_service import QueryRewriterService
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel
from knowflowai.services.retrieval_evaluator_service import RetrievalEvaluatorService
from knowflowai.models.user import User
from knowflowai.models.document import Document

from knowflowai.repositories.user_repository import UserRepository
from knowflowai.repositories.document_repository import DocumentRepository
from knowflowai.repositories.document_chunk_repository import (
    DocumentChunkRepository,
)

from knowflowai.services.document_service import DocumentService
from knowflowai.services.document_ingestion_service import (
    DocumentIngestionService,
)
from knowflowai.services.document_parser_service import DocumentParserService
from knowflowai.services.chunking_service import ChunkingService
from knowflowai.services.embedding_service import EmbeddingService
from knowflowai.services.vector_store_service import VectorStoreService
from knowflowai.services.retrieval_service import RetrievalService

from knowflowai.services.context_builder_service import ContextBuilderService
from knowflowai.services.generation_service import GenerationService
from knowflowai.services.orchestration_service import OrchestrationService

from knowflowai.schemas.rag import RAGRequest
import pytest

from knowflowai.schemas.rag import RAGRequest

from knowflowai.services.context_builder_service import ContextBuilderService
from knowflowai.services.generation_service import GenerationService
from knowflowai.services.orchestration_service import OrchestrationService
class DeterministicLLMProvider:

    def generate(self, prompt: str) -> str:

        if "You are a relevance evaluator" in prompt:
            positions = re.findall(r"Chunk (\d+):", prompt)

            return json.dumps({
                "evaluations": [
                    {
                        "chunk_position": int(position),
                        "is_relevant": True,
                        "reason": "Contains information relevant to the question.",
                    }
                    for position in positions
                ]
            })

        if "query rewriting assistant" in prompt:
            return "Which technologies does KnowFlowAI use?"

        if "search query refinement assistant" in prompt:
            return "KnowFlowAI technologies and architecture"

        return (
            "KnowFlowAI uses FastAPI, SQLite, Ollama, "
            "embeddings, and Qdrant."
        )

@pytest_asyncio.fixture
async def retrieval_setup(tmp_path):
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    async with engine.begin() as connection:
        await connection.run_sync(SQLModel.metadata.create_all)

    async with AsyncSession(engine, expire_on_commit=False) as session:
        user = User(
            full_name="Retrieval Test User",
            email=f"{uuid.uuid4()}@example.com",
            hashed_password="hashed_password",
        )
        user = await UserRepository(session).create(user)

        file_path = tmp_path / "retrieval_test.txt"
        file_path.write_text(
            "KnowFlowAI is a local Agentic RAG application. "
            "It uses FastAPI, SQLite, Ollama, embeddings, and Qdrant. "
            * 100,
            encoding="utf-8",
        )

        document = Document(
            filename="retrieval_test.txt",
            file_path=str(file_path),
            file_hash=str(uuid.uuid4()),
            user_id=user.id,
        )
        document = await DocumentRepository(session).create(document)

        vector_store = VectorStoreService(
            storage_path=str(tmp_path / "qdrant_storage")
        )

        embedding_service = EmbeddingService(
            model_name="nomic-embed-text"
        )

        ingestion_service = DocumentIngestionService(
            document_service=DocumentService(
                DocumentRepository(session)
            ),
            parser_service=DocumentParserService(),
            chunking_service=ChunkingService(),
            embedding_service=embedding_service,
            vector_store_service=vector_store,
            chunk_repository=DocumentChunkRepository(session),
        )

        retrieval_service = RetrievalService(
            embedding_service=embedding_service,
            vector_store_service=vector_store,
        )

        yield (
            ingestion_service,
            retrieval_service,
            document,
            user,
            vector_store,
        )

        vector_store.client.close()

    await engine.dispose()


@pytest.mark.asyncio
async def test_complete_rag_orchestration(retrieval_setup):
    (
        ingestion_service,
        retrieval_service,
        document,
        user,
        vector_store,
    ) = retrieval_setup
    # 1. Ingest the document into Qdrant.
    ingested_document = await ingestion_service.ingest_document(
        document_id=document.id,
        user_id=user.id,
    )

    assert ingested_document.status.value == "completed"

    # 2. Construct the orchestration service using real dependencies.
    # llm_provider = get_llm_provider()
    llm_provider = DeterministicLLMProvider()
    retrieval_evaluator_service = RetrievalEvaluatorService(
        llm_provider=llm_provider,
    )

    generation_service = GenerationService(
        llm_provider=llm_provider,
    )

    query_rewriter_service = QueryRewriterService(
        llm_provider=llm_provider,
    )

    orchestration_service = OrchestrationService(
        retrieval_service=retrieval_service,
        context_builder_service=ContextBuilderService(),
        generation_service=generation_service,
        query_rewriter_service=query_rewriter_service,
        retrieval_evaluator_service=retrieval_evaluator_service,
    )

    # 3. Submit a question through the complete RAG pipeline.
    request = RAGRequest(
        query="Which technologies does KnowFlowAI use?",
        limit=5,
        document_id=document.id,
    )

    result = orchestration_service.answer(
        request=request,
        user_id=str(user.id),
    )

    # 4. Verify the generated answer.
    assert result.query == request.query
    assert result.answer.strip()

    # 5. Verify source references.
    assert result.total_sources > 0
    assert result.total_sources == len(result.sources)

    assert all(
        source.document_id == document.id
        for source in result.sources
    )
