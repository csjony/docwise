import asyncio
from pathlib import Path

import pytest

from docwise.evals.golden import GoldenCase, load_golden
from docwise.evals.ragas_eval import score_case, summarize
from docwise.evals.retrieval import evaluate_retrieval

GOLDEN = Path(__file__).resolve().parent.parent / "evals" / "golden.jsonl"


def test_golden_set_loads():
    cases = load_golden(GOLDEN)
    assert len(cases) >= 20
    assert any(not c.sources for c in cases), "keep at least one unanswerable question"


def test_golden_loader_reports_bad_rows(tmp_path):
    p = tmp_path / "g.jsonl"
    p.write_text('{"question": "q"}\n')
    with pytest.raises(ValueError, match=r"g\.jsonl:1"):
        load_golden(p)


def test_retrieval_quality_gate(retriever):
    """Fails the build if a change makes retrieval worse than the thresholds."""
    report = evaluate_retrieval(retriever, load_golden(GOLDEN))
    assert report.passed, report.as_dict()


def test_ragas_scoring_passes_each_metric_only_its_inputs():
    class Result:
        def __init__(self, v):
            self.value = v

    class Faith:
        async def ascore(self, user_input, response, retrieved_contexts):
            assert retrieved_contexts == ["ctx"]
            return Result(1.0)

    class Recall:
        async def ascore(self, user_input, retrieved_contexts, reference):
            assert reference == "ref"
            return Result(0.5)

    case = GoldenCase("q", "ref", ("a.md",))
    row = asyncio.run(score_case({"faithfulness": Faith(), "context_recall": Recall()}, case, "ans", ["ctx"]))
    assert row == {"faithfulness": 1.0, "context_recall": 0.5}
    assert summarize([row, {"faithfulness": 0.0, "context_recall": 0.5}]) == {
        "context_recall": 0.5,
        "faithfulness": 0.5,
    }


def test_string_similarity_metric_runs_offline():
    from ragas.metrics.collections import NonLLMStringSimilarity

    result = asyncio.run(
        NonLLMStringSimilarity().ascore(reference="25 days of leave", response="25 days of leave")
    )
    assert result.value == pytest.approx(1.0)
