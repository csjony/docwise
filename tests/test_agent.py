import json

import pytest

from docwise.agent import NOT_FOUND, Agent, cite, full_sentence, says, unsupported
from docwise.prompts import STRICT, Claim

from .conftest import ScriptedChatModel


def j(**kw):
    return json.dumps(kw)


def check(claim, quote, supported=True):
    return j(claims=[{"claim": claim, "quote": quote, "supported": supported}])


LONDON = "Hotels are capped at 180 EUR per night in most cities and 250 EUR per night in London"
FRIDAY = "There are no deploys on Fridays or on the day before a public holiday"


def make(retriever, *replies, max_attempts=2):
    model = ScriptedChatModel(replies=list(replies), prompts=[])
    return Agent(model=model, retriever=retriever, max_attempts=max_attempts), model


def test_answers_with_citations(retriever):
    agent, model = make(
        retriever,
        j(query="hotels capped per night in London"),
        j(relevant=[1]),
        j(answer="Hotels in London are capped at 250 EUR per night [1].", citations=[1, 9]),
        check("London hotels are capped at 250 EUR", LONDON),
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
        check("Fridays are fine after 18:00", "", supported=False),
        j(answer="No deploys on Fridays, except SEV1 or SEV2 fixes [1].", citations=[1]),
        check("No deploys on Fridays", FRIDAY),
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
        check("made up", "", supported=False),
        j(answer="still made up [1]", citations=[1]),
        # The model says it's supported, but the sentence it quotes isn't in the passages.
        check("still made up", "Everything made up is true."),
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
        check("25 days", "Full-time staff get 25 days of paid annual leave per calendar year"),
        j(query="carry over unused annual leave"),
        j(relevant=[1]),
        j(answer="Up to 5 days, used by 31 March [1].", citations=[1]),
        check("5 days by 31 March", "Up to 5 unused days can be carried over to the next year"),
    )
    agent.ask("How many leave days do I get?", thread_id="t-chat")
    state = agent.ask("Can I carry them over?", thread_id="t-chat")
    assert "Q: How many leave days do I get?" in model.prompts[4]
    assert len(state["history"]) == 2


def test_the_check_needs_a_real_quote_and_real_numbers():
    ok = Claim(claim="London is capped at 250", quote=LONDON, supported=True)
    assert unsupported("London hotels: 250 EUR [1].", [ok], LONDON) == []
    # A quote may differ in case, spacing and punctuation, but not in words.
    near = Claim(claim="c", quote="hotels are capped  at 180 eur per night in most cities", supported=True)
    assert unsupported("180 EUR [1]", [near], LONDON) == []
    changed = Claim(claim="c", quote=LONDON.replace("250", "350"), supported=True)
    assert unsupported("Capped [1]", [changed], LONDON) == ["c"]
    # Whatever the model says, a number the passages don't have is refused.
    assert unsupported("London hotels: 350 EUR [1].", [ok], LONDON) == ["350"]


@pytest.mark.parametrize(
    ("answer", "claim", "verdict", "outcome"),
    [
        ("250 EUR per night [1].", "Hotels are capped at 250 EUR per night in London", True, "answered"),
        # The same trick the other way round: every word is there, in order, and it's wrong.
        ("180 EUR per night [1].", "Hotels are capped at 180 EUR per night in London", False, "not_found"),
    ],
)
def test_a_shortened_quote_is_checked_against_the_whole_sentence(retriever, answer, claim, verdict, outcome):
    agent, model = make(
        retriever,
        j(query="hotels capped per night in London"),
        j(relevant=[1]),
        j(answer=answer, citations=[1]),
        check(claim, claim),
        j(supported=verdict),
        max_attempts=1,
    )
    state = agent.ask("What's the hotel limit in London?", thread_id=f"t-short-{outcome}")
    assert state["outcome"] == outcome
    # It was shown the sentence as the handbook has it, not as it was quoted.
    assert "180 EUR per night in most cities and 250 EUR per night in London" in model.prompts[-1]


def test_a_quote_is_only_completed_from_one_sentence():
    text = f"{LONDON}. Trains are booked in second class."
    assert full_sentence("capped at 250 EUR per night in London", text) == f"{LONDON}."
    assert full_sentence("Hotels are booked in second class", text) is None
    assert full_sentence("in London", text) is None


def test_a_quote_counts_in_whole_words_and_not_for_a_word_or_two():
    assert says("New staff get 25 days of leave.", "get 25 days")
    assert not says("New staff get 125 days of leave.", "25 days of leave")
    assert not says("The hotel is capped.", "the")
    assert says("Übernachtungen kosten höchstens 180 EUR.", "Übernachtungen kosten höchstens")


def test_the_source_is_the_passage_that_says_it(retriever):
    docs = retriever.invoke("hotels capped per night in London")
    holding = next(i for i, d in enumerate(docs, 1) if "250 EUR per night in London" in d.page_content)
    other = 2 if holding == 1 else 1
    agent, _ = make(
        retriever,
        j(query="hotels capped per night in London"),
        j(relevant=[1, 2]),
        # It names the wrong passage, and one that doesn't exist.
        j(answer=f"Hotels in London: 250 EUR per night [{other}][7].", citations=[other, 7]),
        check("London hotels are capped at 250 EUR", LONDON),
    )
    state = agent.ask("What's the hotel limit in London?", thread_id="t-source")
    assert state["outcome"] == "answered"
    assert state["answer"] == f"Hotels in London: 250 EUR per night. [{holding}]"
    assert [(c["n"], c["source"]) for c in state["citations"]] == [(holding, "expenses.md")]


def test_markers_without_a_source_are_taken_out():
    assert cite("Two [1] and three [4].", [1]) == "Two [1] and three."
    assert cite("Nothing named.", [2, 3]) == "Nothing named. [2][3]"
