"""Prompts and the JSON shapes the model must return."""

from pydantic import BaseModel, Field


class SearchQuery(BaseModel):
    query: str = Field(description="Standalone search query for the document index")


class Relevance(BaseModel):
    relevant: list[int] = Field(description="Numbers of the passages that help answer the question")


class Answer(BaseModel):
    answer: str = Field(description="Answer in plain prose with [n] markers after each claim")
    citations: list[int] = Field(description="Numbers of the passages the answer relies on")


class Grounding(BaseModel):
    grounded: bool
    unsupported: list[str] = Field(default_factory=list, description="Claims the passages do not support")


JSON_RULE = "Reply with one JSON object only, no prose and no code fences. Schema: {schema}"

REWRITE = (
    """You turn a user's question into a search query for an internal document index.
Use the earlier conversation to resolve words like "it" or "that policy".
{hint}
Conversation so far:
{history}

Question: {question}

"""
    + JSON_RULE
)

GRADE = (
    """Decide which passages contain information that helps answer the question.
A passage that only shares words with the question is not relevant.

Question: {question}

Passages:
{passages}

"""
    + JSON_RULE
)

ANSWER = (
    """You answer questions about a team's internal documents.
Use only the passages below. After each claim put the passage number in square
brackets, like [2]. If the passages do not contain the answer, say so plainly
instead of guessing. Keep the answer under 150 words.
{strict}
Question: {question}

Passages:
{passages}

"""
    + JSON_RULE
)

GROUNDING = (
    """Check an answer against its source passages. For each factual claim in the
answer, look for a sentence in the passages that states it; the wording may differ,
and the [n] markers point to the passage to look in. The answer is grounded only if
every claim has such a sentence. List only the claims that have none.

Question: {question}

Answer: {answer}

Passages:
{passages}

"""
    + JSON_RULE
)

STRICT = "Your previous answer made claims the passages do not support. Stay strictly within the passages."
