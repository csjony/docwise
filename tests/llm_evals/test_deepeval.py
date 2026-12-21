"""DeepEval checks with a real judge model.

Skipped unless DOCWISE_RUN_LLM_EVALS=1 (the "LLM evals" workflow sets it and
provides the API keys). Each golden question must be answered faithfully
from the retrieved passages, and unanswerable ones must be declined.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import pytest

from docwise.agent import NOT_FOUND
from docwise.config import get_settings
from docwise.evals.golden import load_golden

pytestmark = [
    pytest.mark.llm_eval,
    pytest.mark.skipif(
        os.getenv("DOCWISE_RUN_LLM_EVALS") != "1", reason="needs DOCWISE_RUN_LLM_EVALS=1 and keys"
    ),
]

CASES = load_golden(Path(__file__).resolve().parents[2] / "evals" / "golden.jsonl")


@pytest.fixture(scope="module")
def agent():
    from docwise.index import build_index
    from docwise.service import build_agent

    settings = get_settings()
    build_index(settings)
    return build_agent(settings)


@pytest.mark.parametrize("case", [c for c in CASES if c.sources], ids=lambda c: c.question[:40])
def test_answer_is_faithful_and_relevant(agent, case):
    from deepeval import assert_test
    from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
    from deepeval.test_case import LLMTestCase

    state = agent.ask(case.question, thread_id=uuid.uuid4().hex)
    test_case = LLMTestCase(
        input=case.question,
        actual_output=state["answer"],
        expected_output=case.reference,
        retrieval_context=[d.page_content for d in state["relevant"]],
    )
    judge = os.getenv("DEEPEVAL_JUDGE_MODEL")  # defaults to DeepEval's own default when unset
    assert_test(
        test_case,
        [FaithfulnessMetric(threshold=0.8, model=judge), AnswerRelevancyMetric(threshold=0.7, model=judge)],
    )


@pytest.mark.parametrize("case", [c for c in CASES if not c.sources], ids=lambda c: c.question[:40])
def test_unanswerable_questions_are_declined(agent, case):
    state = agent.ask(case.question, thread_id=uuid.uuid4().hex)
    assert state["outcome"] == "not_found"
    assert state["answer"] == NOT_FOUND
