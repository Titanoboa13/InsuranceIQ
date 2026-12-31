"""Unit tests for the retrieval experiments: offline, with hand-made vectors."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from pipeline import experiments
from pipeline.evaluator import EvalItem
from pipeline.vector_store import build_store

_VECTORS = {
    "çalınma": [1.0, 0.0, 0.0],
    "yangın": [0.0, 1.0, 0.0],
    "soru: çalınma": [1.0, 0.0, 0.0],
    "soru: konu dışı": [0.0, 0.0, 1.0],
    "soru: ikisi": [0.8, 0.6, 0.0],
}


class _Lookup(Embeddings):
    """Returns the vectors above and counts the questions it embeds."""

    def __init__(self) -> None:
        self.calls = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [_VECTORS[text] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.calls += 1
        return _VECTORS[text]


@pytest.fixture
def index():
    documents = [
        Document(text, metadata={"document_type": kind, "article_id": "A.1", "title": ""})
        for text, kind in (("çalınma", "Kasko"), ("yangın", "Konut"))
    ]
    return build_store(documents, _Lookup())


_ITEMS = [
    EvalItem(1, "factual", "soru: çalınma", ["Kasko A.1"], False, "x"),
    EvalItem(2, "multi_doc", "soru: ikisi", ["Kasko A.1", "Konut A.1"], False, "x"),
    EvalItem(3, "out_of_scope", "soru: konu dışı", [], True, "x"),
]


def test_measure_scores_recall_and_blocked_questions(index) -> None:
    outcome = experiments.measure(_ITEMS, index, hybrid=False, k=8, threshold=0.7)

    assert outcome.recall == pytest.approx(0.75)
    assert (outcome.complete, outcome.blocked, outcome.missed) == (0.5, 1.0, (2,))


def test_lower_threshold_finds_the_missing_article(index) -> None:
    outcome = experiments.measure(_ITEMS, index, hybrid=False, k=8, threshold=0.5)

    assert (outcome.recall, outcome.missed) == (1.0, ())


def test_question_is_embedded_once_even_across_processes(tmp_path) -> None:
    provider, path = _Lookup(), tmp_path / "cache" / "vectors.json"

    first = experiments.CachedQueryEmbeddings(provider, path)
    vector = first.embed_query("soru: ikisi")
    first.embed_query("soru: ikisi")
    again = experiments.CachedQueryEmbeddings(provider, path).embed_query("soru: ikisi")

    assert again == vector == _VECTORS["soru: ikisi"]
    assert provider.calls == 1


def test_another_embedding_model_does_not_reuse_the_vector(tmp_path, monkeypatch) -> None:
    provider = _Lookup()
    cache = experiments.CachedQueryEmbeddings(provider, tmp_path / "vectors.json")
    cache.embed_query("soru: ikisi")

    monkeypatch.setattr(experiments.config, "GEMINI_EMBEDDING_MODEL", "other")
    cache.embed_query("soru: ikisi")

    assert provider.calls == 2


def test_test_split_is_not_used_to_try_many_settings(index, mocker) -> None:
    mocker.patch.object(experiments, "load_index", return_value=index)
    mocker.patch.object(experiments, "load_ground_truth", return_value=[])

    assert len(experiments.run("test")) == 2
    assert len(experiments.run("tuning")) == 18


def test_table_lists_the_missed_questions(index) -> None:
    table = experiments.format_table(
        [experiments.measure(_ITEMS, index, hybrid=True, k=8, threshold=0.7)]
    )

    assert table.splitlines()[2].startswith("| hybrid | 8 | 0.70 |")
