from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from knowflowai.services.query_rewriter_service import QueryRewriterService
from fastapi import FastAPI
from knowflowai.api.exception_handlers import register_exception_handlers
from knowflowai.api.routes.auth import router as auth_router
from knowflowai.api.routes.conversation import router as conversation_router
from knowflowai.api.routes.document import router as document_router
from knowflowai.core.config import settings
from knowflowai.db.database import engine
from knowflowai.services.retrieval_evaluator_service import RetrievalEvaluatorService

from knowflowai.services.embedding_service import EmbeddingService
from knowflowai.services.vector_store_service import VectorStoreService
from knowflowai.services.retrieval_service import RetrievalService
from knowflowai.services.context_builder_service import ContextBuilderService
from knowflowai.services.generation_service import GenerationService
from knowflowai.services.orchestration_service import OrchestrationService
from knowflowai.api.routes.rag import router as rag_router
from knowflowai.llm.factory import get_llm_provider

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Starting KnowFlowAI...")

    # Initialize shared RAG dependencies.
    embedding_service = EmbeddingService(
        model_name=settings.embedding_model,
        base_url=settings.ollama_base_url,
        provider=settings.embedding_provider,
        api_key=settings.embedding_api_key,
        dimensions=settings.embedding_dimensions
    )

    vector_store_service = VectorStoreService(
        storage_path=settings.qdrant_path,
        vector_size=settings.embedding_dimensions,
        collection_name=settings.qdrant_collection_name
    )
    app.state.embedding_service = embedding_service
    app.state.vector_store_service = vector_store_service
    retrieval_service = RetrievalService(
        embedding_service=embedding_service,
        vector_store_service=vector_store_service,
    )

    context_builder_service = ContextBuilderService()

    llm_provider = get_llm_provider()

    generation_service = GenerationService(
        llm_provider=llm_provider,
    )
    query_rewriter_service = QueryRewriterService(
        llm_provider=llm_provider,
    )
    retrieval_evaluator_service = RetrievalEvaluatorService(
        llm_provider=llm_provider,
    )

    orchestration_service = OrchestrationService(
        retrieval_service=retrieval_service,
        context_builder_service=context_builder_service,
        generation_service=generation_service,
        query_rewriter_service=query_rewriter_service,
        retrieval_evaluator_service=retrieval_evaluator_service,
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
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://127.0.0.1:54736", "https://knowflowai-lilac.vercel.app"],
    allow_origin_regex=r"https://knowflowai.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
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
