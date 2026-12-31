"""Unit tests for the usage log and its API endpoints: a temporary database, no network."""

from __future__ import annotations

import sqlite3

import pytest
from fastapi.testclient import TestClient

from api import main
from pipeline import config, request_log
from pipeline.generator import REFUSAL_MESSAGE, GeneratedAnswer

_SOURCE = {"document_type": "Kasko", "article_id": "C.10", "title": "Zamanaşımı"}
_ANSWER = GeneratedAnswer("İki yıl (Kasko C.10).", [_SOURCE], False, 1, 1000, 100)
_REFUSAL = GeneratedAnswer(REFUSAL_MESSAGE, [], True, 0)


@pytest.fixture
def client(monkeypatch) -> TestClient:
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-key")
    return TestClient(main.app)


@pytest.mark.parametrize(
    ("result", "outcome"),
    [
        (_ANSWER, "answered"),
        (GeneratedAnswer("Yanıt", [], False, 2), "uncited"),
        (_REFUSAL, "refused"),
        (None, "error"),
    ],
)
def test_outcomes_are_told_apart(result, outcome) -> None:
    request_log.record_request(result, 1.5)

    (row,) = request_log.read_requests(days=1)

    assert (row["outcome"], row["latency_seconds"], row["helpful"]) == (outcome, 1.5, None)


def test_row_holds_sources_and_cost() -> None:
    request_log.record_request(_ANSWER, 1.0)

    (row,) = request_log.read_requests(days=1)

    assert row["sources"] == ["Kasko C.10"]
    assert row["cost_usd"] == pytest.approx(
        (1000 * config.GENERATION_INPUT_PRICE_PER_MTOK
         + 100 * config.GENERATION_OUTPUT_PRICE_PER_MTOK) / 1_000_000
    )


def test_question_and_answer_are_never_stored(client, mocker) -> None:
    mocker.patch.object(main, "answer_with_guardrails", return_value=_ANSWER)

    client.post("/ask", json={"question": "Adım Ayşe Örnek, poliçem ne zaman biter?"})

    stored = config.REQUEST_LOG_PATH.read_bytes().decode("utf-8", errors="ignore")
    assert "Kasko C.10" in stored
    assert "Ayşe" not in stored and "İki yıl" not in stored


def test_old_requests_are_left_out() -> None:
    request_log.record_request(_ANSWER, 1.0)
    connection = sqlite3.connect(config.REQUEST_LOG_PATH)
    with connection:
        connection.execute("UPDATE requests SET created_at = '2020-01-01T00:00:00+00:00'")
    connection.close()

    assert request_log.read_requests(days=30) == []


def test_failing_log_does_not_cost_the_user_the_answer(client, mocker) -> None:
    mocker.patch.object(main, "answer_with_guardrails", return_value=_ANSWER)
    mocker.patch("sqlite3.connect", side_effect=sqlite3.OperationalError("disk full"))

    response = client.post("/ask", json={"question": "Soru"})

    assert response.status_code == 200
    assert response.json()["request_id"] is None


def test_vote_reaches_the_metrics_without_exposing_ids(client, mocker) -> None:
    mocker.patch.object(main, "answer_with_guardrails", return_value=_ANSWER)
    request_id = client.post("/ask", json={"question": "Soru"}).json()["request_id"]

    vote = client.post("/feedback", json={"request_id": request_id, "helpful": False})
    (row,) = client.get("/metrics").json()

    assert vote.status_code == 204
    assert row["helpful"] is False
    assert request_id not in str(row)


def test_failed_question_is_logged_as_an_error(client, mocker) -> None:
    mocker.patch.object(main, "answer_with_guardrails", side_effect=RuntimeError("quota"))

    assert client.post("/ask", json={"question": "Soru"}).status_code == 502

    assert [row["outcome"] for row in client.get("/metrics").json()] == ["error"]


@pytest.mark.parametrize(("request_id", "status"), [("0" * 32, 404), ("'; DROP TABLE", 422)])
def test_vote_for_an_unknown_answer_is_rejected(client, request_id, status) -> None:
    response = client.post("/feedback", json={"request_id": request_id, "helpful": True})

    assert response.status_code == status


@pytest.mark.parametrize("days", [0, 366, "x"])
def test_metrics_period_is_validated(client, days) -> None:
    assert client.get("/metrics", params={"days": days}).status_code == 422
