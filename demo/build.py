"""Builds the demo page from what runs with no model key: the retrieval step and its quality gate.

Usage: python demo/build.py <out-dir>   (after `docwise index`)
"""

from __future__ import annotations

import html
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from docwise.config import get_settings
from docwise.evals.golden import load_golden
from docwise.evals.retrieval import evaluate_retrieval
from docwise.index import load_index
from docwise.retriever import IndexRetriever

HERE = Path(__file__).parent
QUESTIONS = [
    "Can I deploy on a Friday afternoon?",
    "How many days of annual leave do I get?",
    "Who do I page when the payment service is down at night?",
]


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    settings = get_settings()
    retriever = IndexRetriever(index=load_index(settings), top_k=3)

    blocks = []
    for q in QUESTIONS:
        hits = retriever.invoke(q)
        items = "".join(
            f"<li><b>{html.escape(d.metadata['source'])}</b> "
            f"<span class='muted'>score {d.metadata['score']}</span>"
            f"<p>{html.escape(d.page_content[:320])}{'…' if len(d.page_content) > 320 else ''}</p></li>"
            for d in hits
        )
        blocks.append(f"<div class='q'><h3>{html.escape(q)}</h3><ol>{items}</ol></div>")

    full = IndexRetriever(index=load_index(settings), top_k=settings.top_k)
    report = evaluate_retrieval(full, load_golden("evals/golden.jsonl"))
    page = (HERE / "index.html").read_text()
    page = page.replace("{{HITS}}", "".join(blocks))
    page = page.replace("{{EVAL}}", html.escape(json.dumps(report.as_dict(), indent=2)))
    page = page.replace("{{WHEN}}", datetime.now(UTC).strftime("%d %b %Y, %H:%M UTC"))
    (out / "index.html").write_text(page)
    (out / "demo.css").write_text((HERE / "demo.css").read_text())


if __name__ == "__main__":
    main()
