
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

from knowflowai.core.config import settings


# 1. Create the async database engine
engine = create_async_engine(
    settings.database_url,
    echo=settings.debug
)


# 2. Create the session factory
async_session = sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False
)


# 3. Dependency for FastAPI routes
async def get_session():
    async with async_session() as session:
        yield session
