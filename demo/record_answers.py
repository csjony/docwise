"""Records the agent's answers to the demo page's sample questions with a small open model
running on the CI machine (through Ollama), so the page can show real answers without an API key.

Writes <out-dir>/answers.json. Every answer comes from the same agent code the service runs,
with the model named in DOCWISE_CHAT_MODEL; the page labels them as recorded, not live.

Usage: DOCWISE_CHAT_MODEL=ollama:qwen2.5:7b python demo/record_answers.py <out-dir>
"""

from __future__ import annotations

import json
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from docwise.config import get_settings
from docwise.evals.golden import load_golden
from docwise.service import build_agent

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = 6  # answering takes about a minute a question on a CPU


def main() -> None:
    out = Path(sys.argv[1])
    settings = get_settings()
    agent = build_agent(settings)
    # Log each step's parsed reply, so a refusal in CI's output shows which step said no.
    # It also keeps the last draft and the check's verdict, so the page can show a draft
    # that the grounding check held back instead of only "not found".
    original = agent._call
    last: dict = {}

    def logged(template, schema, **values):
        out = original(template, schema, **values)
        print(f"    {schema.__name__}: {out.model_dump() if out else None}", flush=True)
        if out is not None and schema.__name__ in ("Answer", "Grounding"):
            last[schema.__name__] = out.model_dump()
        return out

    agent._call = logged  # type: ignore[method-assign]
    golden = load_golden(ROOT / "evals" / "golden.jsonl")
    # The page's first suggestions, plus one question the docs don't answer.
    picked = golden[: SAMPLES - 1] + [g for g in golden if not g.sources][:1]
    answers = []
    for case in picked:
        last.clear()
        started = time.perf_counter()
        state = agent.ask(case.question, thread_id=str(uuid.uuid4()))
        answers.append(
            {
                "question": case.question,
                "outcome": state.get("outcome"),
                "answer": state.get("answer", ""),
                "citations": [{"n": c["n"], "source": c["source"]} for c in state.get("citations", [])],
                "searches": state.get("search_attempts", 0),
                "drafts": state.get("answer_attempts", 0),
                "seconds": round(time.perf_counter() - started, 1),
                "expected": case.reference,
                "expected_sources": list(case.sources),
                "held_back": (
                    {"draft": last["Answer"]["answer"], "check": last.get("Grounding")}
                    if state.get("outcome") != "answered" and "Answer" in last
                    else None
                ),
            }
        )
        a = answers[-1]
        kept = len(state.get("relevant", []))
        line = f"{a['outcome']:>9} {a['seconds']:>6}s kept={kept} drafts={a['drafts']}"
        print(f"{line} {case.question}", flush=True)
    (out / "answers.json").write_text(
        json.dumps(
            {
                "model": settings.chat_model.partition(":")[2],
                "recorded": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
                "answers": answers,
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
