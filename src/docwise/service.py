"""Wires settings, index, model and agent together."""

from __future__ import annotations

from functools import lru_cache

from docwise.agent import Agent
from docwise.config import Settings, get_settings
from docwise.conversations import make_checkpointer
from docwise.index import load_index
from docwise.llm import make_chat_model
from docwise.retriever import IndexRetriever


def build_agent(settings: Settings) -> Agent:
    retriever = IndexRetriever(index=load_index(settings), top_k=settings.top_k)
    return Agent(
        model=make_chat_model(settings.chat_model),
        retriever=retriever,
        max_attempts=settings.max_attempts,
        checkpointer=make_checkpointer(settings.database_url),
    )


@lru_cache
def default_agent() -> Agent:
    return build_agent(get_settings())
