
from contextlib import asynccontextmanager

from fastapi import FastAPI

from knowflowai.api.routes.auth import router as auth_router
from knowflowai.core.config import settings
from knowflowai.db.database import engine
from knowflowai.api.routes.document import router as document_router

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Starting KnowFlowAI...")

    yield

    print("Shutting down KnowFlowAI...")
    await engine.dispose()


app = FastAPI(
    title=settings.app_name,
    debug=settings.debug,
    lifespan=lifespan
)


@app.get("/health", tags=["Health"])
async def health_check():
    return {
        "status": "healthy",
        "application": settings.app_name
    }


app.include_router(auth_router)
app.include_router(document_router)


