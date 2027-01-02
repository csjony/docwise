"""Building, saving and loading the document index (LlamaIndex)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter

from docwise.config import Settings
from docwise.embeddings import make_embedding

SUPPORTED = [".md", ".txt"]
MANIFEST = "docwise-manifest.json"
# Raise when splitting or the built-in embedding changes, so existing indexes are rebuilt.
FORMAT = 2


class StaleIndex(RuntimeError):
    """The index was built from other documents or settings than the ones in use."""


@dataclass(frozen=True)
class BuildReport:
    files: int
    chunks: int
    fingerprint: str
    rebuilt: bool


def _fingerprint(docs_dir: Path, settings: Settings) -> str:
    h = hashlib.sha256()
    h.update(f"{FORMAT}|{settings.embeddings}|{settings.chunk_size}|{settings.chunk_overlap}".encode())
    for p in sorted(docs_dir.rglob("*")):
        if p.is_file() and p.suffix in SUPPORTED:
            h.update(str(p.relative_to(docs_dir)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def build_index(settings: Settings, *, force: bool = False) -> BuildReport:
    """Index every .md/.txt file under docs_dir. Skips work when nothing changed."""
    docs_dir, out = settings.docs_dir, settings.index_dir
    if not docs_dir.is_dir():
        raise FileNotFoundError(f"docs directory {docs_dir} does not exist")
    fp = _fingerprint(docs_dir, settings)
    manifest = out / MANIFEST
    if not force and manifest.exists():
        old = json.loads(manifest.read_text())
        if old.get("fingerprint") == fp:
            return BuildReport(old["files"], old["chunks"], fp, rebuilt=False)

    reader = SimpleDirectoryReader(input_dir=str(docs_dir), recursive=True, required_exts=SUPPORTED)
    documents = reader.load_data()
    for d in documents:
        rel = Path(d.metadata.get("file_path", "")).resolve().relative_to(docs_dir.resolve())
        d.metadata = {"source": str(rel)}
    # Split on Markdown headings first so a chunk keeps its section, then cap size.
    pipeline = IngestionPipeline(
        transformations=[
            MarkdownNodeParser(),
            SentenceSplitter(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap),
        ]
    )
    nodes = pipeline.run(documents=documents)
    for n in nodes:
        n.excluded_embed_metadata_keys = ["source"]
        n.excluded_llm_metadata_keys = []

    index = VectorStoreIndex(nodes, embed_model=make_embedding(settings.embeddings))
    out.mkdir(parents=True, exist_ok=True)
    index.storage_context.persist(persist_dir=str(out))
    files = len({d.metadata["source"] for d in documents})
    manifest.write_text(json.dumps({"fingerprint": fp, "files": files, "chunks": len(nodes)}))
    return BuildReport(files, len(nodes), fp, rebuilt=True)


def load_index(settings: Settings) -> VectorStoreIndex:
    if not (settings.index_dir / MANIFEST).exists():
        raise FileNotFoundError(f"no index in {settings.index_dir}; run `docwise index` first")
    # Searching with another embedding than the one that built the index gives confident nonsense,
    # and an index of other documents answers from those. Without the documents at hand (an index
    # shipped on its own) there is nothing to compare.
    built = json.loads((settings.index_dir / MANIFEST).read_text())["fingerprint"]
    if settings.docs_dir.is_dir() and built != _fingerprint(settings.docs_dir, settings):
        raise StaleIndex("the documents or settings changed since the last `docwise index`; run it again")
    ctx = StorageContext.from_defaults(persist_dir=str(settings.index_dir))
    index = load_index_from_storage(ctx, embed_model=make_embedding(settings.embeddings))
    assert isinstance(index, VectorStoreIndex)
    return index
