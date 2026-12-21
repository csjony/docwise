"""RAGAS metrics on the golden set, judged by a real model.

Runs from the "LLM evals" workflow or `docwise eval ragas`; needs an API key
for the judge (DOCWISE_EVAL_JUDGE, default "anthropic:claude-opus-5-5").
"""

from __future__ import annotations

import asyncio
import os
import statistics
import uuid
from typing import Any

from docwise.config import Settings
from docwise.evals.golden import GoldenCase


def _judge() -> Any:
    from ragas.llms import llm_factory

    provider, _, model = os.getenv("DOCWISE_EVAL_JUDGE", "anthropic:claude-opus-5-5").partition(":")
    if provider == "anthropic":
        from anthropic import AsyncAnthropic

        return llm_factory(model, provider="anthropic", client=AsyncAnthropic())
    from openai import AsyncOpenAI

    return llm_factory(model, provider="openai", client=AsyncOpenAI())


async def score_case(
    metrics: dict[str, Any], case: GoldenCase, answer: str, contexts: list[str]
) -> dict[str, float]:
    """Score one answered case with every metric (each metric picks its inputs)."""
    inputs = {
        "user_input": case.question,
        "response": answer,
        "retrieved_contexts": contexts,
        "reference": case.reference,
    }
    out = {}
    for name, metric in metrics.items():
        import inspect

        wanted = inspect.signature(metric.ascore).parameters
        result = await metric.ascore(**{k: v for k, v in inputs.items() if k in wanted})
        out[name] = float(result.value)
    return out


def summarize(rows: list[dict[str, float]]) -> dict[str, float]:
    names = sorted({k for r in rows for k in r})
    return {n: round(statistics.fmean(r[n] for r in rows if n in r), 3) for n in names}


def run_ragas(cases: list[GoldenCase], settings: Settings) -> dict[str, Any]:
    from ragas.metrics.collections import ContextPrecisionWithReference, ContextRecall, Faithfulness

    from docwise.index import build_index
    from docwise.service import build_agent

    build_index(settings)
    agent = build_agent(settings)
    judge = _judge()
    metrics = {
        "faithfulness": Faithfulness(llm=judge),
        "context_recall": ContextRecall(llm=judge),
        "context_precision": ContextPrecisionWithReference(llm=judge),
    }

    async def run() -> list[dict[str, float]]:
        rows = []
        for case in cases:
            if not case.sources:
                continue
            state = agent.ask(case.question, thread_id=uuid.uuid4().hex)
            contexts = [d.page_content for d in state.get("relevant", [])] or [""]
            rows.append(await score_case(metrics, case, state["answer"], contexts))
        return rows

    rows = asyncio.run(run())
    return {"cases": len(rows), "scores": summarize(rows)}
