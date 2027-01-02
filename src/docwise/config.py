"""Settings read from DOCWISE_* environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DOCWISE_", env_file=".env", extra="ignore")

    # Any model string that langchain's init_chat_model accepts, for example
    # "anthropic:claude-opus-5-5", "openai:gpt-5.1" or "google_vertexai:gemini-2.5-pro".
    chat_model: str = "anthropic:claude-opus-5-5"
    # "hash" works offline and is what the tests use; "openai:<model>" uses
    # an OpenAI-compatible embeddings endpoint (OpenRouter, LiteLLM, ...).
    embeddings: str = "hash"
    docs_dir: Path = Path("sample_docs")
    index_dir: Path = Path(".docwise/index")
    chunk_size: int = Field(default=400, ge=100, le=4000)
    chunk_overlap: int = Field(default=60, ge=0, le=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    # How many times the agent may rewrite the search or redo an answer.
    max_attempts: int = Field(default=2, ge=1, le=5)
    max_question_chars: int = 1000
    # Comma-separated API keys for the HTTP API. Without any, the API answers everyone, unless
    # require_api_key is set (the container image sets it): then it answers no one.
    api_keys: str = ""
    require_api_key: bool = False
    # PostgreSQL for conversations; empty keeps the recent ones in this process only.
    database_url: str = ""


@lru_cache
def get_settings() -> Settings:
    return Settings()
