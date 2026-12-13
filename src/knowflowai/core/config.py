##  Pydantic BaseSettings reading database URLs, JWT secret keys, and Ollama/Qdrant host settings from .env.

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field

class Settings(BaseSettings):
    # Application
    app_name: str = "KnowFlow AI"
    debug: bool = False
    # conversational RAG
    conversation_history_max_messages: int = Field(default=20,gt=0,multiple_of=2)
    # Database
    database_backend: str = "neon"
    database_url: str 
    database_url_pooled: str
    sqlite_database_url: str = "sqlite+aiosqlite:///./data/sqlite/knowflow.db"

    # Authentication
    jwt_secret_key: str
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30

    # LLM
    ollama_base_url: str = "http://localhost:11434"
    llm_provider: str = "ollama"
    embedding_model: str = "nomic-embed-text"
    embedding_provider: str = "ollama"
    embedding_api_key: str | None = None
    embedding_dimensions: int = Field(default=768, gt=0)
    llm_base_url: str = "http://localhost:11434"
    llm_model: str = "qwen2.5:7b"
    llm_api_key: str | None = None
    llm_timeout_seconds: float = Field(default=60.0, gt=0)
    llm_max_retries: int = Field(default=3, ge=0)
    llm_retry_initial_delay_seconds: float = Field(default=1.0, ge=0)

    # Qdrant
    qdrant_path: str = "./data/qdrant"
    qdrant_collection_name: str = "knowflowai_chunks"
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()
