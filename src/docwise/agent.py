"""The question-answering agent, as a LangGraph state machine.

    rewrite -> retrieve -> grade --(relevant)--> answer -> check --(grounded)--> done
                  ^          |                      ^        |
                  +--(none, retry)                  +--(not grounded, retry)
    Any branch that runs out of attempts ends in an honest "not found".

The model is asked for JSON at each step. If a reply cannot be parsed the
step fails safe: no passage counts as relevant and no answer counts as
grounded, so the agent never presents an unchecked answer.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, TypedDict, TypeVar

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from docwise import prompts
from docwise.conversations import RecentConversations

log = logging.getLogger(__name__)

NOT_FOUND = "I couldn't find this in the documents, so I won't guess."

HISTORY = 10  # turns kept per conversation; the prompt uses the last three

M = TypeVar("M", bound=BaseModel)


def _plain(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def says(passage: str, quote: str) -> bool:
    """Whether the quote is in the passage, word for word. Whole words only, or "25 days" would be
    found in "125 days", and at least three of them, or "the" would prove anything."""
    words = _plain(quote)
    return len(words.split()) >= 3 and f" {words} " in f" {_plain(passage)} "


def full_sentence(quote: str, passages: str) -> str | None:
    """The sentence a shortened quote was taken from: same words, same order, some left out."""
    wanted = _plain(quote).split()
    if len(wanted) < 4:
        return None
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", passages):
        words = iter(_plain(sentence).split())
        if all(w in words for w in wanted):
            return sentence.strip()
    return None


def unsupported(answer: str, claims: list[prompts.Claim], passages: str) -> list[str]:
    """What in the answer the passages don't back up.

    The model's word isn't enough: the sentence it quotes must really be in the passages,
    and so must every number in the answer.
    """
    bad = [c.claim for c in claims if not (c.supported and says(passages, c.quote))]
    known = set(_plain(passages).split())
    numbers = re.findall(r"\b\d+\b", re.sub(r"\[\d+\]", "", answer))
    return bad + [n for n in numbers if n not in known]


def cite(answer: str, sources: list[int]) -> str:
    """Leaves only the [n] markers of passages that back the answer. One that lost all its markers
    gets its sources named at the end."""
    kept = re.sub(r"\s*\[(\d+)\]", lambda m: m.group(0) if int(m.group(1)) in sources else "", answer).strip()
    return kept if re.search(r"\[\d+\]", kept) else f"{kept} {''.join(f'[{n}]' for n in sources)}"


class Turn(TypedDict):
    question: str
    answer: str


def _recent(old: list[Turn], new: list[Turn]) -> list[Turn]:
    return (old + new)[-HISTORY:]


class State(TypedDict, total=False):
    question: str
    query: str
    documents: list[Document]
    relevant: list[Document]
    answer: str
    citations: list[dict[str, Any]]
    search_attempts: int
    answer_attempts: int
    grounded: bool
    outcome: Literal["answered", "not_found"]
    history: Annotated[list[Turn], _recent]


@dataclass
class Agent:
    model: BaseChatModel
    retriever: BaseRetriever
    max_attempts: int = 2
    checkpointer: Any = field(default_factory=RecentConversations)

    def __post_init__(self) -> None:
        g = StateGraph(State)
        g.add_node("rewrite", self._rewrite)
        g.add_node("retrieve", self._retrieve)
        g.add_node("grade", self._grade)
        g.add_node("answer", self._answer)
        g.add_node("check", self._check)
        g.add_node("not_found", self._not_found)
        g.add_node("finish", self._finish)
        g.add_edge(START, "rewrite")
        g.add_edge("rewrite", "retrieve")
        g.add_edge("retrieve", "grade")
        g.add_conditional_edges("grade", self._after_grade, ["answer", "rewrite", "not_found"])
        g.add_edge("answer", "check")
        g.add_conditional_edges("check", self._after_check, ["finish", "answer", "not_found"])
        g.add_edge("not_found", "finish")
        g.add_edge("finish", END)
        self.graph = g.compile(checkpointer=self.checkpointer)

    # -- public API ----------------------------------------------------------

    def ask(self, question: str, *, thread_id: str, callbacks: list[Any] | None = None) -> State:
        """Answer one question. thread_id keeps the conversation for follow-ups."""
        config: RunnableConfig = {
            "configurable": {"thread_id": thread_id},
            "callbacks": callbacks or [],
            "metadata": {"langfuse_session_id": thread_id},
            "recursion_limit": 25,
        }
        fresh: State = {
            "question": question,
            "query": "",
            "documents": [],
            "relevant": [],
            "answer": "",
            "citations": [],
            "search_attempts": 0,
            "answer_attempts": 0,
            "grounded": False,
        }
        # One save per question, at the end: the steps in between are in the trace.
        return self.graph.invoke(fresh, config, durability="exit")  # type: ignore[return-value]

    # -- helpers --------------------------------------------------------------

    def _call(self, template: str, schema: type[M], **values: Any) -> M | None:
        parser = PydanticOutputParser(pydantic_object=schema)
        text = template.format(schema=schema.model_json_schema(), **values)
        reply = self.model.invoke(text)
        try:
            return parser.parse(reply.text)
        except Exception:  # model replied with something that is not the schema
            log.warning("could not parse %s reply", schema.__name__)
            return None

    @staticmethod
    def _passages(docs: list[Document]) -> str:
        return "\n\n".join(
            f"[{i}] ({d.metadata.get('source')})\n{d.page_content}" for i, d in enumerate(docs, 1)
        )

    # -- nodes ----------------------------------------------------------------

    def _rewrite(self, state: State) -> State:
        history = "\n".join(f"Q: {t['question']}\nA: {t['answer']}" for t in state.get("history", [])[-3:])
        hint = ""
        if state.get("search_attempts", 0) > 0:
            hint = f"The query {state.get('query')!r} found nothing useful; try different words."
        out = self._call(
            prompts.REWRITE,
            prompts.SearchQuery,
            question=state["question"],
            history=history or "(none)",
            hint=hint,
        )
        query = out.query.strip() if out and out.query.strip() else state["question"]
        return {"query": query, "search_attempts": state.get("search_attempts", 0) + 1}

    def _retrieve(self, state: State) -> State:
        return {"documents": self.retriever.invoke(state["query"])}

    def _grade(self, state: State) -> State:
        docs = state["documents"]
        if not docs:
            return {"relevant": []}
        out = self._call(
            prompts.GRADE, prompts.Relevance, question=state["question"], passages=self._passages(docs)
        )
        keep = sorted({i for i in (out.relevant if out else []) if 1 <= i <= len(docs)})
        return {"relevant": [docs[i - 1] for i in keep]}

    def _after_grade(self, state: State) -> str:
        if state["relevant"]:
            return "answer"
        return "rewrite" if state["search_attempts"] < self.max_attempts else "not_found"

    def _answer(self, state: State) -> State:
        docs = state["relevant"]
        strict = prompts.STRICT if state.get("answer_attempts", 0) > 0 else ""
        out = self._call(
            prompts.ANSWER,
            prompts.Answer,
            question=state["question"],
            passages=self._passages(docs),
            strict=strict,
        )
        attempts = state.get("answer_attempts", 0) + 1
        if out is None:
            return {"answer": "", "citations": [], "answer_attempts": attempts}
        marked = {int(n) for n in re.findall(r"\[(\d+)\]", out.answer)}
        cited = sorted(i for i in marked | set(out.citations) if 1 <= i <= len(docs))
        return {
            "answer": out.answer.strip(),
            "citations": self._citations(docs, cited),
            "answer_attempts": attempts,
        }

    @staticmethod
    def _citations(docs: list[Document], numbers: list[int]) -> list[dict[str, Any]]:
        return [
            {"n": i, "source": docs[i - 1].metadata.get("source"), "text": docs[i - 1].page_content}
            for i in numbers
        ]

    def _check(self, state: State) -> State:
        if not state["answer"] or not state["citations"]:
            return {"grounded": False}
        out = self._call(
            prompts.GROUNDING,
            prompts.Grounding,
            question=state["question"],
            answer=state["answer"],
            passages=self._passages(state["relevant"]),
        )
        docs = state["relevant"]
        passages = "\n".join(d.page_content for d in docs)
        claims = [self._in_full(c, passages) for c in out.claims] if out else []
        if not claims or unsupported(state["answer"], claims, passages):
            return {"grounded": False}
        # The passages the quotes are in are the sources, whichever ones the model named: a link
        # to a page that doesn't say it is worse than none.
        named = {c["n"] for c in state["citations"]}
        sources: set[int] = set()
        for c in claims:
            holding = [i for i, d in enumerate(docs, 1) if says(d.page_content, c.quote)]
            sources.update([i for i in holding if i in named] or holding[:1])
        numbers = sorted(sources)
        if not numbers:
            return {"grounded": False}
        return {
            "grounded": True,
            "answer": cite(state["answer"], numbers),
            "citations": self._citations(docs, numbers),
        }

    def _in_full(self, claim: prompts.Claim, passages: str) -> prompts.Claim:
        """A quote with its middle left out can change what a sentence says, so it doesn't count
        as it stands: the model is shown the whole sentence and asked about the claim again."""
        if not claim.supported or says(passages, claim.quote):
            return claim
        sentence = full_sentence(claim.quote, passages)
        if sentence is None:
            return claim
        out = self._call(prompts.SENTENCE, prompts.Verdict, sentence=sentence, claim=claim.claim)
        return prompts.Claim(claim=claim.claim, quote=sentence, supported=bool(out and out.supported))

    def _after_check(self, state: State) -> str:
        if state["grounded"]:
            return "finish"
        return "answer" if state["answer_attempts"] < self.max_attempts else "not_found"

    def _not_found(self, state: State) -> State:
        return {"answer": NOT_FOUND, "citations": [], "grounded": False}

    def _finish(self, state: State) -> State:
        outcome: Literal["answered", "not_found"] = "answered" if state.get("grounded") else "not_found"
        return {"outcome": outcome, "history": [{"question": state["question"], "answer": state["answer"]}]}
