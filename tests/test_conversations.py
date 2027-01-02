import json
import os
import uuid

import pytest

from docwise.agent import HISTORY, NOT_FOUND, Agent
from docwise.conversations import RecentConversations, forget, make_checkpointer

from .conftest import ScriptedChatModel

DATABASE_URL = os.getenv("TEST_DATABASE_URL", "")


def asks(retriever, checkpointer, times):
    """An agent whose model finds nothing, which takes the fewest calls per question."""
    replies = [json.dumps({"query": "q"}), json.dumps({"relevant": []})] * times
    model = ScriptedChatModel(replies=replies, prompts=[])
    return Agent(model=model, retriever=retriever, max_attempts=1, checkpointer=checkpointer), model


def test_only_recent_conversations_stay_in_memory(retriever):
    kept = RecentConversations(limit=3)
    agent, _ = asks(retriever, kept, 6)
    for i in range(5):
        agent.ask(f"question {i}", thread_id=f"t{i}")
    assert sorted(kept.storage) == ["t2", "t3", "t4"]
    assert {thread for thread, *_ in kept.blobs} <= {"t2", "t3", "t4"}
    # Asking again counts as recent.
    assert len(agent.ask("one more", thread_id="t2")["history"]) == 2
    assert list(kept._order) == ["t3", "t4", "t2"]


def test_a_long_conversation_keeps_its_last_turns(retriever):
    agent, _ = asks(retriever, RecentConversations(), HISTORY + 2)
    for i in range(HISTORY + 2):
        state = agent.ask(f"question {i}", thread_id="long")
    assert [t["question"] for t in state["history"]] == [f"question {i}" for i in range(2, HISTORY + 2)]


@pytest.mark.skipif(not DATABASE_URL, reason="needs TEST_DATABASE_URL")
def test_another_instance_continues_a_conversation_from_postgres(retriever):
    thread = uuid.uuid4().hex
    first, _ = asks(retriever, make_checkpointer(DATABASE_URL), 1)
    first.ask("How many leave days do I get?", thread_id=thread)
    second, model = asks(retriever, make_checkpointer(DATABASE_URL), 1)
    state = second.ask("Can I carry them over?", thread_id=thread)
    assert f"Q: How many leave days do I get?\nA: {NOT_FOUND}" in model.prompts[0]
    assert len(state["history"]) == 2

    assert forget(DATABASE_URL, older_than_days=1) == 0
    assert forget(DATABASE_URL, older_than_days=-1) >= 1
    third, model = asks(retriever, make_checkpointer(DATABASE_URL), 1)
    assert len(third.ask("And now?", thread_id=thread)["history"]) == 1
