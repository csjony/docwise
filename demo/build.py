"""Builds the demo page data from what runs with no model key: the index, retrieval
and its quality gate. The page then searches the same index in the browser.

Writes data.json (chunks with their stored embedding vectors, the golden set with
Python's results for every question, the prompts the agent fills in) and copies
the page files.

Usage: python demo/build.py <out-dir>   (after `docwise index`)
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

from docwise import prompts
from docwise.config import get_settings
from docwise.embeddings import _STOP, FORMS
from docwise.evals.golden import load_golden
from docwise.evals.retrieval import MIN_HIT_RATE, MIN_MRR, evaluate_retrieval
from docwise.index import load_index
from docwise.retriever import IndexRetriever

HERE = Path(__file__).parent


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    settings = get_settings()
    index = load_index(settings)
    retriever = IndexRetriever(index=index, top_k=settings.top_k)

    # The vectors LlamaIndex stored for each chunk, sparse, so the browser scores the
    # same index instead of embedding the documents again.
    vectors = index.vector_store.data.embedding_dict
    nodes = index.docstore.docs
    chunks = []
    for node_id, node in nodes.items():
        vec = vectors[node_id]
        chunks.append(
            {
                "id": node_id,
                "source": node.metadata.get("source", "?"),
                "section": node.metadata.get("header_path", ""),
                "text": node.get_content(),
                "vec": [[i, round(v, 6)] for i, v in enumerate(vec) if v],
            }
        )

    golden = load_golden("evals/golden.jsonl")
    cases = []
    for case in golden:
        hits = retriever.invoke(case.question)
        cases.append(
            {
                "question": case.question,
                "reference": case.reference,
                "sources": case.sources,
                "hits": [{"id": d.metadata["chunk_id"], "score": d.metadata["score"]} for d in hits],
            }
        )
    report = evaluate_retrieval(retriever, golden)

    docs = {p.name: p.read_text() for p in sorted(settings.docs_dir.glob("*.md"))}
    data = {
        "when": datetime.now(UTC).isoformat(timespec="seconds"),
        "dim": len(next(iter(vectors.values()))),
        "stop": sorted(_STOP),
        "forms": FORMS,
        "top_k": settings.top_k,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "chunks": chunks,
        "docs": docs,
        "golden": cases,
        "report": report.as_dict() | {"thresholds": {"hit_rate": MIN_HIT_RATE, "mrr": MIN_MRR}},
        "prompts": {"grade": prompts.GRADE, "answer": prompts.ANSWER, "grounding": prompts.GROUNDING},
        # As the agent formats them into the prompts (str() of the JSON schema dict).
        "schemas": {
            "grade": str(prompts.Relevance.model_json_schema()),
            "answer": str(prompts.Answer.model_json_schema()),
        },
    }
    (out / "data.json").write_text(json.dumps(data, ensure_ascii=False))
    for name in ("index.html", "app.js", "page.css", "blake2b.mjs", "icon.svg"):
        shutil.copy(HERE / name, out / name)
    shutil.copytree(HERE / "fonts", out / "fonts", dirs_exist_ok=True)
    print(f"demo: {len(chunks)} chunks, {len(cases)} questions, MRR {report.mrr:.3f}")


if __name__ == "__main__":
    main()
