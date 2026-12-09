
from contextlib import asynccontextmanager

from fastapi import FastAPI
from knowflowai.api.exception_handlers import register_exception_handlers
from knowflowai.api.routes.auth import router as auth_router
from knowflowai.api.routes.conversation import router as conversation_router
from knowflowai.api.routes.document import router as document_router
from knowflowai.core.config import settings
from knowflowai.db.database import engine

from knowflowai.services.embedding_service import EmbeddingService
from knowflowai.services.vector_store_service import VectorStoreService
from knowflowai.services.retrieval_service import RetrievalService
from knowflowai.services.context_builder_service import ContextBuilderService
from knowflowai.services.generation_service import GenerationService
from knowflowai.services.orchestration_service import OrchestrationService
from knowflowai.api.routes.rag import router as rag_router

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Starting KnowFlowAI...")

    # Initialize shared RAG dependencies.
    embedding_service = EmbeddingService(
        model_name=settings.embedding_model,
        base_url=settings.ollama_base_url,
    )

    vector_store_service = VectorStoreService(
        storage_path=settings.qdrant_path,
    )
    app.state.embedding_service = embedding_service
    app.state.vector_store_service = vector_store_service
    retrieval_service = RetrievalService(
        embedding_service=embedding_service,
        vector_store_service=vector_store_service,
    )

    context_builder_service = ContextBuilderService()

    generation_service = GenerationService(
        model_name=settings.llm_model,
        base_url=settings.ollama_base_url,
    )

    orchestration_service = OrchestrationService(
        retrieval_service=retrieval_service,
        context_builder_service=context_builder_service,
        generation_service=generation_service,
    )

    # Make the orchestration service available to API dependencies.
    app.state.orchestration_service = orchestration_service

    try:
        yield
    finally:
        print("Shutting down KnowFlowAI...")

        vector_store_service.client.close()
        await engine.dispose()


app = FastAPI(
    title=settings.app_name,
    debug=settings.debug,
    lifespan=lifespan,
)
register_exception_handlers(app)

@app.get("/health", tags=["Health"])
async def health_check():
    return {
        "status": "healthy",
        "application": settings.app_name,
    }


app.include_router(auth_router)
app.include_router(document_router)
app.include_router(rag_router)
app.include_router(conversation_router)