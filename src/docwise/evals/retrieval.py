"""Retrieval metrics that need no model: hit rate and mean reciprocal rank.

These run in CI on every push, so a change to chunking or embeddings that
hurts retrieval fails the build before anyone pays for an LLM eval.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langchain_core.retrievers import BaseRetriever

from docwise.evals.golden import GoldenCase

MIN_HIT_RATE = 0.85
MIN_MRR = 0.65


@dataclass
class RetrievalReport:
    cases: int
    hit_rate: float
    mrr: float
    misses: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.hit_rate >= MIN_HIT_RATE and self.mrr >= MIN_MRR

    def as_dict(self) -> dict[str, Any]:
        return {
            "cases": self.cases,
            "hit_rate": round(self.hit_rate, 3),
            "mrr": round(self.mrr, 3),
            "thresholds": {"hit_rate": MIN_HIT_RATE, "mrr": MIN_MRR},
            "passed": self.passed,
            "misses": self.misses,
        }


def evaluate_retrieval(retriever: BaseRetriever, cases: list[GoldenCase]) -> RetrievalReport:
    scored = [c for c in cases if c.sources]
    hits, rr, misses = 0, 0.0, []
    for case in scored:
        sources = [d.metadata.get("source") for d in retriever.invoke(case.question)]
        rank = next((i for i, s in enumerate(sources, 1) if s in case.sources), None)
        if rank is None:
            misses.append(case.question)
            continue
        hits += 1
        rr += 1 / rank
    n = len(scored) or 1
    return RetrievalReport(cases=len(scored), hit_rate=hits / n, mrr=rr / n, misses=misses)
