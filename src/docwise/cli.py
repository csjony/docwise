"""Command line: docwise index | ask | serve | eval | forget."""

from __future__ import annotations

import argparse
import json
import sys
import uuid

from docwise.config import get_settings


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="docwise")
    sub = p.add_subparsers(dest="cmd", required=True)
    ix = sub.add_parser("index", help="index the docs folder")
    ix.add_argument("--force", action="store_true")
    ask = sub.add_parser("ask", help="ask one question")
    ask.add_argument("question")
    srv = sub.add_parser("serve", help="run the HTTP API")
    srv.add_argument("--port", type=int, default=8080)
    ev = sub.add_parser("eval", help="run an evaluation suite")
    ev.add_argument("suite", choices=["retrieval", "ragas"])
    ev.add_argument("--golden", default="evals/golden.jsonl")
    fg = sub.add_parser("forget", help="delete conversations nobody has continued for a while")
    fg.add_argument("--days", type=int, default=30)
    args = p.parse_args(argv)
    settings = get_settings()

    if args.cmd == "index":
        from docwise.index import build_index

        r = build_index(settings, force=args.force)
        print(json.dumps({"files": r.files, "chunks": r.chunks, "rebuilt": r.rebuilt}))
    elif args.cmd == "ask":
        from docwise.service import default_agent
        from docwise.tracing import tracing_callbacks

        state = default_agent().ask(args.question, thread_id=uuid.uuid4().hex, callbacks=tracing_callbacks())
        print(state["answer"])
        for c in state["citations"]:
            print(f"  [{c['n']}] {c['source']}")
    elif args.cmd == "serve":
        import uvicorn

        uvicorn.run("docwise.api:app", host="0.0.0.0", port=args.port)  # noqa: S104 - container entrypoint
    elif args.cmd == "forget":
        from docwise.conversations import forget

        if not settings.database_url:
            p.error("set DOCWISE_DATABASE_URL; without it conversations live only as long as the process")
        print(json.dumps({"forgotten": forget(settings.database_url, older_than_days=args.days)}))
    elif args.cmd == "eval":
        from docwise.evals.golden import load_golden

        golden = load_golden(args.golden)
        if args.suite == "retrieval":
            from docwise.evals.retrieval import evaluate_retrieval
            from docwise.index import build_index, load_index
            from docwise.retriever import IndexRetriever

            build_index(settings)
            report = evaluate_retrieval(
                IndexRetriever(index=load_index(settings), top_k=settings.top_k), golden
            )
            print(json.dumps(report.as_dict(), indent=2))
            return 0 if report.passed else 1
        from docwise.evals.ragas_eval import run_ragas

        print(json.dumps(run_ragas(golden, settings), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
