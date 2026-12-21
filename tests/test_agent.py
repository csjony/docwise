import json

from docwise.agent import NOT_FOUND, Agent
from docwise.prompts import STRICT

from .conftest import ScriptedChatModel


def j(**kw):
    return json.dumps(kw)


def make(retriever, *replies, max_attempts=2):
    model = ScriptedChatModel(replies=list(replies), prompts=[])
    return Agent(model=model, retriever=retriever, max_attempts=max_attempts), model


def test_answers_with_citations(retriever):
    agent, model = make(
        retriever,
        j(query="hotels capped per night in London"),
        j(relevant=[1]),
        j(answer="Hotels in London are capped at 250 EUR per night [1].", citations=[1, 9]),
        j(grounded=True, unsupported=[]),
    )
    state = agent.ask("What's the hotel limit in London?", thread_id="t-answer")
    assert state["outcome"] == "answered"
    assert "250 EUR" in state["answer"]
    # Citation 9 does not exist and is dropped; citation 1 points at the expenses doc.
    assert [c["n"] for c in state["citations"]] == [1]
    assert state["citations"][0]["source"] == "expenses.md"
    assert len(model.prompts) == 4


def test_retries_search_then_says_not_found(retriever):
    agent, model = make(
        retriever,
        j(query="stock price"),
        j(relevant=[]),
        j(query="share price valuation"),
        j(relevant=[]),
    )
    state = agent.ask("What is the stock price?", thread_id="t-none")
    assert state["outcome"] == "not_found"
    assert state["answer"] == NOT_FOUND
    assert state["citations"] == []
    assert state["search_attempts"] == 2
    assert "found nothing useful" in model.prompts[2]


def test_ungrounded_answer_is_redone_strictly(retriever):
    agent, model = make(
        retriever,
        j(query="friday deploys"),
        j(relevant=[1]),
        j(answer="Fridays are fine after 18:00 [1].", citations=[1]),
        j(grounded=False, unsupported=["Fridays are fine after 18:00"]),
        j(answer="No deploys on Fridays, except SEV1 or SEV2 fixes [1].", citations=[1]),
        j(grounded=True, unsupported=[]),
    )
    state = agent.ask("Can I deploy on Friday?", thread_id="t-strict")
    assert state["outcome"] == "answered"
    assert state["answer"].startswith("No deploys on Fridays")
    assert STRICT in model.prompts[4]


def test_gives_up_after_repeated_ungrounded_answers(retriever):
    agent, _ = make(
        retriever,
        j(query="q"),
        j(relevant=[1]),
        j(answer="made up [1]", citations=[1]),
        j(grounded=False, unsupported=["made up"]),
        j(answer="still made up [1]", citations=[1]),
        j(grounded=True, unsupported=["still made up"]),
    )
    state = agent.ask("Can I deploy on Friday?", thread_id="t-giveup")
    assert state["outcome"] == "not_found"
    assert state["answer"] == NOT_FOUND


def test_unparseable_replies_fail_safe(retriever):
    agent, _ = make(retriever, "sure!", "these look relevant", "sure!", "no json here")
    state = agent.ask("What is the hotel limit?", thread_id="t-garbage")
    # The rewrite falls back to the raw question, grading keeps nothing, and
    # the agent ends honestly instead of answering unchecked.
    assert state["outcome"] == "not_found"


def test_answer_without_citations_is_not_accepted(retriever):
    agent, model = make(
        retriever,
        j(query="q"),
        j(relevant=[1]),
        j(answer="Probably 250 EUR.", citations=[]),
        j(answer="Probably 250 EUR.", citations=[]),
    )
    state = agent.ask("What is the hotel limit in London?", thread_id="t-nocite")
    assert state["outcome"] == "not_found"
    assert len(model.prompts) == 4  # no grounding call for an uncited answer


def test_follow_up_sees_earlier_turn(retriever):
    agent, model = make(
        retriever,
        j(query="annual leave days"),
        j(relevant=[1]),
        j(answer="25 days [1].", citations=[1]),
        j(grounded=True, unsupported=[]),
        j(query="carry over unused annual leave"),
        j(relevant=[1]),
        j(answer="Up to 5 days, used by 31 March [1].", citations=[1]),
        j(grounded=True, unsupported=[]),
    )
    agent.ask("How many leave days do I get?", thread_id="t-chat")
    state = agent.ask("Can I carry them over?", thread_id="t-chat")
    assert "Q: How many leave days do I get?" in model.prompts[4]
    assert len(state["history"]) == 2
