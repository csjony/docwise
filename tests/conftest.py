from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from docwise.config import Settings
from docwise.index import build_index, load_index
from docwise.retriever import IndexRetriever

ROOT = Path(__file__).resolve().parent.parent


class ScriptedChatModel(BaseChatModel):
    """Replies with canned strings in order and records every prompt."""

    replies: list[str]
    prompts: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        self.prompts.append("\n".join(str(m.content) for m in messages))
        if not self.replies:
            raise AssertionError(f"model called more often than scripted; last prompt:\n{self.prompts[-1]}")
        reply = self.replies.pop(0)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])


@pytest.fixture(scope="session")
def settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    tmp = tmp_path_factory.mktemp("docwise")
    docs = tmp / "docs"
    shutil.copytree(ROOT / "sample_docs", docs)
    s = Settings(docs_dir=docs, index_dir=tmp / "index", embeddings="hash", top_k=4, api_keys="")
    build_index(s)
    return s


@pytest.fixture(scope="session")
def retriever(settings: Settings) -> IndexRetriever:
    return IndexRetriever(index=load_index(settings), top_k=settings.top_k)
