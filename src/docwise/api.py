"""HTTP API (FastAPI). Runs on Cloud Run behind IAM or an API key."""

from __future__ import annotations

import hashlib
import hmac
import logging
import uuid
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field, StringConstraints

from docwise import __version__
from docwise.agent import Agent
from docwise.config import Settings, get_settings
from docwise.service import default_agent
from docwise.tracing import tracing_callbacks

log = logging.getLogger(__name__)


class AskRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3)]
    conversation_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{8,64}$")


class Citation(BaseModel):
    n: int
    source: str
    text: str


class AskResponse(BaseModel):
    conversation_id: str
    answer: str
    answered: bool
    citations: list[Citation]


def require_key(
    settings: Annotated[Settings, Depends(get_settings)],
    x_api_key: Annotated[str | None, Header()] = None,
) -> str:
    """Checks the key and returns a short name for its owner."""
    keys = [k.strip() for k in settings.api_keys.split(",") if k.strip()]
    if not keys:
        if settings.require_api_key:
            log.error("DOCWISE_API_KEYS is empty, so every request is refused")
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, "Docwise is not ready: no API keys are set"
            )
        return "open"
    given = (x_api_key or "").encode()
    if not any([hmac.compare_digest(given, k.encode()) for k in keys]):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing or invalid x-api-key")
    return hashlib.sha256(given).hexdigest()[:12]


def get_agent() -> Agent:
    try:
        return default_agent()
    except Exception as exc:  # missing index or model credentials
        log.exception("agent could not start")
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, f"Docwise is not ready: {type(exc).__name__}"
        ) from None


app = FastAPI(title="Docwise", version=__version__)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/ask", response_model=AskResponse)
def ask(
    req: AskRequest,
    caller: Annotated[str, Depends(require_key)],
    agent: Annotated[Agent, Depends(get_agent)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> Any:
    question = req.question
    if len(question) > settings.max_question_chars:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            f"question is longer than {settings.max_question_chars} characters",
        )
    conv = req.conversation_id or uuid.uuid4().hex
    try:
        # Conversations belong to the key they started with: the same id under another key is a new one.
        state = agent.ask(question, thread_id=f"{caller}-{conv}", callbacks=tracing_callbacks())
    except Exception:
        log.exception("agent failed")
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "the model provider failed; try again") from None
    return AskResponse(
        conversation_id=conv,
        answer=state["answer"],
        answered=state["outcome"] == "answered",
        citations=[Citation(**c) for c in state["citations"]],
    )
