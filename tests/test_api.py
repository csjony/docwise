import json

import pytest
from fastapi.testclient import TestClient

from docwise.agent import Agent
from docwise.api import app, get_agent
from docwise.config import Settings, get_settings

from .conftest import ScriptedChatModel


def j(**kw):
    return json.dumps(kw)


@pytest.fixture
def client(retriever, settings):
    model = ScriptedChatModel(
        replies=[
            j(query="annual leave days for full-time staff"),
            j(relevant=[1]),
            j(answer="25 days [1].", citations=[1]),
            j(
                claims=[
                    {
                        "claim": "25 days",
                        "quote": "Full-time staff get 25 days of paid annual leave per calendar year",
                        "supported": True,
                    }
                ]
            ),
        ],
        prompts=[],
    )
    agent = Agent(model=model, retriever=retriever)
    app.dependency_overrides[get_agent] = lambda: agent
    app.dependency_overrides[get_settings] = lambda: settings.model_copy(update={"api_keys": "k1,k2"})
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_ask_requires_key(client):
    assert client.post("/v1/ask", json={"question": "How many leave days?"}).status_code == 401
    r = client.post("/v1/ask", json={"question": "How many leave days?"}, headers={"x-api-key": "bad"})
    assert r.status_code == 401
    r = client.post(
        "/v1/ask", json={"question": "How many leave days?"}, headers={"x-api-key": "schlüssel".encode()}
    )
    assert r.status_code == 401


def test_ask_returns_answer_and_sources(client):
    r = client.post("/v1/ask", json={"question": "How many leave days?"}, headers={"x-api-key": "k2"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["answered"] is True
    assert body["citations"][0]["source"] == "leave.md"
    assert len(body["conversation_id"]) == 32


def test_ask_validates_input(client):
    h = {"x-api-key": "k1"}
    assert client.post("/v1/ask", json={"question": "x"}, headers=h).status_code == 422
    assert client.post("/v1/ask", json={"question": "     "}, headers=h).status_code == 422
    assert (
        client.post(
            "/v1/ask", json={"question": "valid question", "conversation_id": "../etc"}, headers=h
        ).status_code
        == 422
    )
    assert client.post("/v1/ask", json={"question": "q" * 1001}, headers=h).status_code == 422


def test_model_failure_is_502(retriever, settings):
    class Boom(ScriptedChatModel):
        def _generate(self, *a, **k):
            raise RuntimeError("provider down")

    broken = Agent(model=Boom(replies=[], prompts=[]), retriever=retriever)
    app.dependency_overrides[get_agent] = lambda: broken
    app.dependency_overrides[get_settings] = lambda: settings
    try:
        r = TestClient(app).post("/v1/ask", json={"question": "anything at all"})
        assert r.status_code == 502
    finally:
        app.dependency_overrides.clear()


def test_healthz():
    assert TestClient(app).get("/healthz").json() == {"status": "ok"}


def test_settings_defaults_use_claude():
    assert Settings().chat_model.startswith("anthropic:")


def test_unconfigured_agent_is_503(settings, monkeypatch):
    def fail():
        raise FileNotFoundError("no index")

    monkeypatch.setattr("docwise.api.default_agent", fail)
    app.dependency_overrides[get_settings] = lambda: settings
    try:
        r = TestClient(app).post("/v1/ask", json={"question": "anything at all"})
        assert r.status_code == 503
        assert "FileNotFoundError" in r.json()["detail"]
    finally:
        app.dependency_overrides.clear()


def test_missing_model_credentials_is_not_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    from docwise.llm import MissingCredentials, make_chat_model

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    with pytest.raises(MissingCredentials):
        make_chat_model("anthropic:claude-opus-5-5")


def test_a_deployment_without_keys_answers_no_one(settings):
    app.dependency_overrides[get_settings] = lambda: settings.model_copy(
        update={"api_keys": " , ", "require_api_key": True}
    )
    app.dependency_overrides[get_agent] = lambda: pytest.fail("must not get this far")
    try:
        r = TestClient(app).post("/v1/ask", json={"question": "anything at all"})
        assert r.status_code == 503
    finally:
        app.dependency_overrides.clear()


def test_a_conversation_belongs_to_the_key_it_started_with(settings):
    seen = []

    class Agent:
        def ask(self, question, *, thread_id, callbacks):
            seen.append(thread_id)
            return {"answer": "a", "outcome": "not_found", "citations": []}

    app.dependency_overrides[get_agent] = Agent
    app.dependency_overrides[get_settings] = lambda: settings.model_copy(update={"api_keys": "k1,k2"})
    try:
        for key in ("k1", "k2", "k1"):
            body = {"question": "and the next year?", "conversation_id": "customer-1"}
            r = TestClient(app).post("/v1/ask", json=body, headers={"x-api-key": key})
            assert r.json()["conversation_id"] == "customer-1"
    finally:
        app.dependency_overrides.clear()
    assert seen[0] == seen[2] != seen[1]
    assert "k1" not in seen[0].split("-")
