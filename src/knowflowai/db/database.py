
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from sqlalchemy.engine import make_url

from knowflowai.core.config import settings


def get_database_url() -> str:
    """Return the configured database URL."""

    if settings.database_backend == "sqlite":
        return settings.sqlite_database_url

    if settings.database_backend == "neon":
        url = make_url(settings.database_url_pooled)

        # Convert PostgreSQL URL to SQLAlchemy's asyncpg dialect.
        if url.drivername in ("postgresql", "postgres"):
            url = url.set(drivername="postgresql+asyncpg")

        # Normalize PostgreSQL SSL parameters for asyncpg.
        query = dict(url.query)

        if "sslmode" in query:
            query["ssl"] = query.pop("sslmode")

        query.pop("channel_binding", None)

        url = url.set(query=query)

        return url.render_as_string(hide_password=False)

    raise ValueError(
        f"Unsupported database backend: {settings.database_backend}"
    )
engine = create_async_engine(
    get_database_url(),
    echo=settings.debug,
    pool_pre_ping=True,
)

async_session = sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)

async def get_session():
    async with async_session() as session:
        yield session
