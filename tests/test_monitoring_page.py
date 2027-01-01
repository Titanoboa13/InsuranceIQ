"""Unit tests for the monitoring page and the feedback buttons: HTTP mocked, no network."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from ui import app, monitoring

_APP_PATH = Path(app.__file__)
_REQUEST_ID = "a" * 32


def _row(created_at: str, outcome: str = "answered", **changes) -> dict:
    return {
        "created_at": created_at, "latency_seconds": 2.0, "outcome": outcome,
        "sources": ["Kasko C.10"] if outcome == "answered" else [], "input_tokens": 1000,
        "output_tokens": 50, "cost_usd": 0.001, "model": "m", "helpful": None, **changes,
    }


def _open_page(mocker, rows: list[dict]) -> AppTest:
    mocker.patch("httpx.get", return_value=httpx.Response(200, json=rows))
    return AppTest.from_function(_monitoring_script, default_timeout=15).run()


def _monitoring_script() -> None:
    """The page as a script of its own; AppTest runs this source."""
    from ui import monitoring

    monitoring.render()


def test_menu_links_to_functions_that_render(mocker) -> None:
    """A page given as a file is not run as "__main__" and once stayed blank."""
    page = mocker.patch("streamlit.Page")
    mocker.patch("streamlit.navigation")

    app.main()

    assert [call.args[0] for call in page.call_args_list] == [app.render, monitoring.render]


def test_page_summarises_the_log(mocker) -> None:
    page = _open_page(
        mocker,
        [
            _row("2027-01-02T10:00:00+00:00", helpful=True),
            _row("2027-01-02T09:00:00+00:00", latency_seconds=4.0, helpful=False),
            _row("2027-01-01T09:00:00+00:00", "refused", latency_seconds=3.0, cost_usd=0.0),
            _row("2027-01-01T08:00:00+00:00", "error", latency_seconds=60.0, cost_usd=0.0),
        ],
    )

    assert not page.exception
    shown = {metric.label: metric.value for metric in page.metric}
    assert shown == {
        "Soru": "4", "Hata": "1", "Ret oranı": "%33", "Medyan süre": "3.0 sn",
        "Tahmini maliyet": "$0.0020", "Yararlı oyu": "1 / 2",
    }
    # 09:00 UTC on the 1st is still the 1st in Istanbul: two days in the table.
    assert list(page.dataframe[0].value["Gün"]) == ["2027-01-01", "2027-01-02"]


def test_late_evening_utc_counts_for_the_next_day_in_istanbul(mocker) -> None:
    page = _open_page(mocker, [_row("2027-01-01T22:30:00+00:00")])

    assert list(page.dataframe[0].value["Gün"]) == ["2027-01-02"]


def test_day_without_questions_is_shown_as_zero(mocker) -> None:
    page = _open_page(
        mocker, [_row("2027-01-03T09:00:00+00:00"), _row("2027-01-01T09:00:00+00:00")]
    )

    table = page.dataframe[0].value
    assert list(table["Gün"]) == ["2027-01-01", "2027-01-02", "2027-01-03"]
    assert list(table["Soru"]) == [1, 0, 1]


@pytest.mark.parametrize("outcome", ["error", "refused"])
def test_page_survives_a_period_without_any_answer(mocker, outcome) -> None:
    page = _open_page(mocker, [_row("2027-01-01T09:00:00+00:00", outcome)])

    assert not page.exception


def test_page_without_requests_or_api(mocker) -> None:
    assert _open_page(mocker, []).info[0].value == "Bu dönemde soru sorulmamış."

    mocker.patch("httpx.get", side_effect=httpx.ConnectError("x"))
    page = AppTest.from_function(_monitoring_script, default_timeout=15).run()
    assert "ulaşılamıyor" in page.error[0].value


def _ask(mocker, request_id: str | None) -> tuple[AppTest, object]:
    """Ask a question; the same mock then receives the vote."""
    answer = {
        "answer": "İki yıl (Kasko C.10).", "grounded": True, "refused": False,
        "citations": [{"document": "Kasko", "article_id": "C.10", "title": "Zamanaşımı"}],
        "request_id": request_id,
    }
    post = mocker.patch("httpx.post", return_value=httpx.Response(200, json=answer))
    page = AppTest.from_file(str(_APP_PATH), default_timeout=15).run()
    page.text_area[0].set_value("Zaman aşımı kaç yıl?")
    return page.button[0].click().run(), post


@pytest.mark.parametrize(("label", "helpful"), [("Yararlı", True), ("Yararsız", False)])
def test_vote_is_sent_once_and_the_answer_stays(mocker, label, helpful) -> None:
    page, post = _ask(mocker, _REQUEST_ID)
    post.return_value = httpx.Response(204)

    next(b for b in page.button if b.label == label).click().run()

    assert not page.exception
    assert post.call_args.args[0].endswith("/feedback")
    assert post.call_args.kwargs["json"] == {"request_id": _REQUEST_ID, "helpful": helpful}
    assert page.markdown[0].value == "İki yıl (Kasko C.10)."
    assert [b.label for b in page.button] == ["Sor"]


def test_no_vote_buttons_when_the_request_was_not_logged(mocker) -> None:
    page, _ = _ask(mocker, None)

    assert [b.label for b in page.button] == ["Sor"]


def test_failed_vote_is_reported_and_can_be_retried(mocker) -> None:
    page, post = _ask(mocker, _REQUEST_ID)
    post.return_value = httpx.Response(404, json={"detail": "Değerlendirilecek yanıt bulunamadı."})

    next(b for b in page.button if b.label == "Yararlı").click().run()

    assert page.error[0].value == "Değerlendirilecek yanıt bulunamadı."
    assert len(page.button) == 3


def test_count_axes_show_each_whole_number_once() -> None:
    assert monitoring.count_ticks(1) == [0, 1]
    assert monitoring.count_ticks(2) == [0, 1, 2]
    assert monitoring.count_ticks(10) == [0, 3, 6, 9]
