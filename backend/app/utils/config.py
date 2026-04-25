from __future__ import annotations

import os
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = Field(default="Pars IT Local AI Chatbot", validation_alias="APP_NAME")
    ollama_base_url: str = Field(default="http://localhost:11434", validation_alias="OLLAMA_BASE_URL")
    default_chat_model: str = Field(default="qwen2.5:0.5b", validation_alias="DEFAULT_CHAT_MODEL")
    default_embedding_model: str = Field(
        default="nomic-embed-text",
        validation_alias="DEFAULT_EMBEDDING_MODEL",
    )
    default_system_prompt: str = Field(
        default=(
            "You are a helpful local AI assistant. Answer clearly, stay concise, "
            "and use retrieved knowledge when available."
        ),
        validation_alias="DEFAULT_SYSTEM_PROMPT",
    )
    ollama_timeout: float = Field(default=120.0, validation_alias="OLLAMA_TIMEOUT")
    rag_chunk_size: int = Field(default=700, validation_alias="RAG_CHUNK_SIZE")
    rag_chunk_overlap: int = Field(default=120, validation_alias="RAG_CHUNK_OVERLAP")
    sqlite_path: str = Field(
        default=str(BASE_DIR / "data" / "chat_memory.db"),
        validation_alias="SQLITE_PATH",
    )
    vector_index_path: str = Field(
        default=str(BASE_DIR / "vector_store" / "faiss.index"),
        validation_alias="VECTOR_INDEX_PATH",
    )
    vector_metadata_path: str = Field(
        default=str(BASE_DIR / "vector_store" / "metadata.json"),
        validation_alias="VECTOR_METADATA_PATH",
    )
    frontend_dir: str = Field(default=str(BASE_DIR.parent / "frontend"), validation_alias="FRONTEND_DIR")
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])


settings = Settings()

Path(settings.sqlite_path).parent.mkdir(parents=True, exist_ok=True)
Path(settings.vector_index_path).parent.mkdir(parents=True, exist_ok=True)
Path(settings.vector_metadata_path).parent.mkdir(parents=True, exist_ok=True)
Path(settings.frontend_dir).mkdir(parents=True, exist_ok=True)

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
