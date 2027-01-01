"""Unit tests for what the web UI needs from the API: streaming, article texts, limits."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessageChunk

from api import main, rate_limit
from api.rate_limit import RateLimiter
from pipeline import articles, config, generator
from pipeline.context_builder import ContextBundle
from pipeline.generator import GeneratedAnswer
from pipeline.ingest import chunk_by_articles, persist_index
from pipeline.vector_store import build_store

_SOURCE = {"document_type": "Kasko", "article_id": "C.10", "title": "Zamanaşımı"}


class _Zeros(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


@pytest.fixture
def client(monkeypatch) -> TestClient:
    monkeypatch.setattr(main.config, "GEMINI_API_KEY", "test-key")
    return TestClient(main.app)


# --- Streaming ---------------------------------------------------------------


def _stream(client: TestClient) -> list[dict]:
    response = client.post("/ask/stream", json={"question": "Zaman aşımı?"})
    assert response.status_code == 200
    return [json.loads(line) for line in response.text.splitlines()]


def test_stream_sends_drafts_then_the_checked_answer(client, mocker) -> None:
    def pipeline(question, on_text):
        on_text("İki ")
        on_text("yıl (Kaynak 1).")
        return GeneratedAnswer("İki yıl (Kasko C.10).", [_SOURCE], False, 1)

    mocker.patch.object(main, "answer_with_guardrails", pipeline)

    *drafts, final = _stream(client)

    assert drafts == [
        {"type": "draft", "text": "İki "},
        {"type": "draft", "text": "yıl (Kaynak 1)."},
    ]
    assert final["type"] == "final"
    assert final["answer"] == "İki yıl (Kasko C.10)."
    assert final["citations"][0]["article_id"] == "C.10"
    assert len(final["request_id"]) == 32


def test_stream_reports_a_failure_without_provider_details(client, mocker) -> None:
    mocker.patch.object(main, "answer_with_guardrails", side_effect=RuntimeError("gizli"))

    assert _stream(client) == [{"type": "error", "detail": main._UPSTREAM_DETAIL}]


def test_generator_passes_pieces_on_and_returns_the_whole_reply(mocker) -> None:
    mocker.patch.object(generator, "retrieve", return_value=[])
    bundle = ContextBundle("[Kaynak 1 | Kasko C.10]\n2 yıl", [_SOURCE], 1)
    mocker.patch.object(generator, "build_context", return_value=bundle)
    model = mocker.patch.object(generator, "get_generation_model").return_value
    model.stream.return_value = iter(
        [
            AIMessageChunk("İki ", usage_metadata=_usage(10, 1)),
            AIMessageChunk("yıl (Kasko C.10).", usage_metadata=_usage(0, 4)),
        ]
    )
    pieces: list[str] = []

    result, _ = generator.answer_with_context("Soru", on_text=pieces.append)

    assert pieces == ["İki ", "yıl (Kasko C.10)."]
    assert result.answer == "İki yıl (Kasko C.10)."
    assert (result.input_tokens, result.output_tokens) == (10, 5)


def _usage(input_tokens: int, output_tokens: int) -> dict[str, int]:
    total = input_tokens + output_tokens
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total,
    }


# --- Articles ----------------------------------------------------------------


@pytest.fixture
def index(monkeypatch, tmp_path):
    """An index with one split article and one article that contains a clause."""
    sentences = " ".join(f"Cümle numara {n} burada yazıyor." for n in range(80))
    text = (
        f"A.1- Kapsam\n{sentences}\n"
        "C.11- Özel Şartlar\nKloz uygulanır.\nDahili Su Klozu\nSu hasarı kapsanır.\n"
    )
    persist_index(build_store(chunk_by_articles(text, "konut", "Konut"), _Zeros()), tmp_path)
    monkeypatch.setattr(config, "FAISS_INDEX_PATH", tmp_path)
    return sentences


def test_split_article_is_returned_whole_and_without_repeats(client, index) -> None:
    body = client.get("/articles/Konut/A.1").json()

    assert len(body["sections"]) == 1
    assert " ".join(body["sections"][0].split()) == f"A.1- Kapsam {index}"


def test_clauses_are_separate_sections(client, index) -> None:
    sections = articles.read_article("Konut", "C.11")

    assert [section.splitlines()[0] for section in sections] == [
        "C.11- Özel Şartlar",
        "Dahili Su Klozu",
    ]


def test_unknown_article_is_404_and_missing_index_503(client, index, monkeypatch, tmp_path) -> None:
    assert client.get("/articles/Konut/Z.9").status_code == 404
    monkeypatch.setattr(config, "FAISS_INDEX_PATH", tmp_path / "missing")
    assert client.get("/articles/Konut/A.1").status_code == 503


# --- Limits ------------------------------------------------------------------


@pytest.fixture
def clock(mocker):
    return mocker.patch.object(rate_limit.time, "monotonic", return_value=1000.0)


def test_visitor_limit_is_per_visitor_and_expires(clock) -> None:
    limiter = RateLimiter(per_visitor_hour=2, total_day=0)
    assert [limiter.check("a") for _ in range(3)] == [0, 0, 3600]
    assert limiter.check("b") == 0

    clock.return_value += 3601
    assert limiter.check("a") == 0
    assert set(limiter._visitors) == {"a"}


def test_daily_limit_covers_everybody_and_rejected_questions_do_not_count(clock) -> None:
    limiter = RateLimiter(per_visitor_hour=0, total_day=2)
    limiter.check("a")
    clock.return_value += 60
    limiter.check("b")

    assert limiter.check("c") == 24 * 3600 - 60
    clock.return_value += 24 * 3600 - 60
    assert limiter.check("c") == 0


def test_no_limits_by_default() -> None:
    limiter = RateLimiter(0, 0)
    assert {limiter.check("a") for _ in range(100)} == {0}


@pytest.mark.parametrize("path", ["/ask", "/ask/stream"])
def test_api_answers_429_without_running_the_pipeline(client, mocker, monkeypatch, path) -> None:
    monkeypatch.setattr(main, "_limiter", RateLimiter(1, 0))
    pipeline = mocker.patch.object(
        main, "answer_with_guardrails", return_value=GeneratedAnswer("x", [], True)
    )
    client.post(path, json={"question": "Soru"})

    response = client.post(path, json={"question": "Soru"})

    assert response.status_code == 429
    assert int(response.headers["Retry-After"]) > 3500
    assert "60 dakika" in response.json()["detail"]
    pipeline.assert_called_once()


def test_forwarded_address_counts_only_behind_a_trusted_proxy(client, mocker, monkeypatch) -> None:
    check = mocker.patch.object(main._limiter, "check", return_value=0)
    mocker.patch.object(
        main, "answer_with_guardrails", return_value=GeneratedAnswer("x", [], True)
    )
    headers = {"X-Forwarded-For": "1.1.1.1, 2.2.2.2"}

    client.post("/ask", json={"question": "Soru"}, headers=headers)
    monkeypatch.setattr(config, "TRUST_PROXY_HEADERS", True)
    client.post("/ask", json={"question": "Soru"}, headers=headers)

    assert [call.args[0] for call in check.call_args_list] == ["testclient", "2.2.2.2"]
