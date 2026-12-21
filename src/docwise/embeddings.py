"""Embedding models.

HashEmbedding is a deterministic bag-of-words embedding (hashing trick over
word unigrams and bigrams). It needs no network, so tests and the offline
retrieval eval are reproducible; production uses a real embedding model.
"""

import hashlib
import itertools
import math
import re
from typing import Any

from llama_index.core.embeddings import BaseEmbedding
from pydantic import Field

_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "its",
        "my",
        "of",
        "on",
        "or",
        "our",
        "the",
        "this",
        "to",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "you",
        "your",
    }
)


def _tokens(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOP]


class HashEmbedding(BaseEmbedding):
    dim: int = Field(default=1024, gt=0)

    @classmethod
    def class_name(cls) -> str:
        return "HashEmbedding"

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        toks = _tokens(text)
        grams = toks + [f"{a}_{b}" for a, b in itertools.pairwise(toks)]
        for g in grams:
            h = int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "big")
            vec[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._embed(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._embed(text)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._embed(query)


def make_embedding(spec: str) -> Any:
    """Build an embedding model from "hash" or "openai:<model>"."""
    if spec == "hash":
        return HashEmbedding()
    provider, _, model = spec.partition(":")
    if provider == "openai" and model:
        try:
            from llama_index.embeddings.openai import OpenAIEmbedding
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("pip install llama-index-embeddings-openai to use OpenAI embeddings") from exc
        return OpenAIEmbedding(model=model)
    raise ValueError(f"unknown embeddings setting {spec!r}; use 'hash' or 'openai:<model>'")
