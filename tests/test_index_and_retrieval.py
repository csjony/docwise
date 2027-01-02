import math
import shutil

import pytest

from docwise.config import Settings
from docwise.embeddings import HashEmbedding, make_embedding, stem
from docwise.index import StaleIndex, build_index, load_index


def test_hash_embedding_is_deterministic_and_normalised():
    e = HashEmbedding()
    a = e.get_text_embedding("Hotels in London are capped at 250 EUR")
    assert a == e.get_text_embedding("Hotels in London are capped at 250 EUR")
    assert math.isclose(sum(v * v for v in a), 1.0, rel_tol=1e-6)


def test_hash_embedding_ranks_related_text_higher():
    e = HashEmbedding()
    q = e.get_query_embedding("hotel limit london")
    near = e.get_text_embedding("Hotels are capped at 250 EUR per night in London")
    far = e.get_text_embedding("Acknowledge a page within 5 minutes")
    dot = lambda x, y: sum(i * j for i, j in zip(x, y, strict=True))  # noqa: E731
    assert dot(q, near) > dot(q, far)


def test_everyday_forms_of_a_word_match():
    assert stem("laptops") == stem("laptop")
    assert stem("reimbursed") == stem("reimburse") == stem("reimbursing")
    assert stem("policies") == stem("policy")
    assert stem("lose") == stem("lost")
    # Short words and look-alikes stay apart.
    assert stem("need") == "need"
    assert stem("access") == "access"


def test_a_question_in_other_words_finds_its_page(retriever):
    def first(q):
        return retriever.invoke(q)[0].metadata["source"]

    assert first("what happens if I lose my laptop") == "security.md"
    assert first("how much vacation do I get") == "leave.md"


def test_make_embedding_rejects_unknown():
    with pytest.raises(ValueError):
        make_embedding("magic")


def test_retriever_returns_sources_and_scores(retriever):
    docs = retriever.invoke("Can I deploy on a Friday?")
    assert docs[0].metadata["source"] == "deploys.md"
    assert all("score" in d.metadata and "chunk_id" in d.metadata for d in docs)


def test_build_skips_when_nothing_changed_and_rebuilds_on_change(tmp_path, settings):
    docs = tmp_path / "docs"
    shutil.copytree(settings.docs_dir, docs)
    s = Settings(docs_dir=docs, index_dir=tmp_path / "ix", embeddings="hash")
    first = build_index(s)
    assert first.rebuilt and first.files == 6
    assert not build_index(s).rebuilt
    (docs / "new.md").write_text("# Parking\nVisitors park in level 2.")
    again = build_index(s)
    assert again.rebuilt and again.files == 7


def test_load_without_index_explains(tmp_path):
    with pytest.raises(FileNotFoundError, match="docwise index"):
        load_index(Settings(index_dir=tmp_path / "missing"))


def test_missing_docs_dir(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_index(Settings(docs_dir=tmp_path / "nope", index_dir=tmp_path / "ix"))


def test_an_index_of_other_documents_or_settings_is_refused(tmp_path, settings):
    docs = tmp_path / "docs"
    shutil.copytree(settings.docs_dir, docs)
    s = Settings(docs_dir=docs, index_dir=tmp_path / "ix", embeddings="hash")
    build_index(s)
    load_index(s)
    with pytest.raises(StaleIndex):
        load_index(s.model_copy(update={"embeddings": "openai:text-embedding-3-small"}))
    (docs / "leave.md").write_text("# Leave\nEveryone gets 30 days.")
    with pytest.raises(StaleIndex):
        load_index(s)
