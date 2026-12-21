"""LangChain retriever over a LlamaIndex index."""

from __future__ import annotations

from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from llama_index.core import VectorStoreIndex
from pydantic import ConfigDict


class IndexRetriever(BaseRetriever):
    """Returns the top_k chunks with their source file and similarity score."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    index: VectorStoreIndex
    top_k: int = 5
    min_score: float = 0.0

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun, **_: Any
    ) -> list[Document]:
        hits = self.index.as_retriever(similarity_top_k=self.top_k).retrieve(query)
        docs = []
        for h in hits:
            score = float(h.score or 0.0)
            if score < self.min_score:
                continue
            docs.append(
                Document(
                    page_content=h.node.get_content(),
                    metadata={
                        "source": h.node.metadata.get("source", "?"),
                        "chunk_id": h.node.node_id,
                        "score": round(score, 4),
                    },
                )
            )
        return docs
