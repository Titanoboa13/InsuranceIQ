"""Unit tests for the Streamlit UI (CLAUDE.md Section 9): HTTP mocked, no network."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from ui import app

_APP_PATH = str(Path(app.__file__))
_ANSWER = {
    "answer": "İki yıl (Kasko C.10).",
    "citations": [{"document": "Kasko", "article_id": "C.10", "title": "Zamanaşımı"}],
    "grounded": True,
    "refused": False,
}


def _submit(question: str) -> AppTest:
    """Load the page, type a question and press the button."""
    page = AppTest.from_file(_APP_PATH, default_timeout=15).run()
    page.text_area[0].set_value(question)
    return page.button[0].click().run()


def _mock_post(mocker, status: int = 200, **kwargs):
    """Replace the HTTP call with a canned response."""
    return mocker.patch("httpx.post", return_value=httpx.Response(status, **kwargs))


def test_page_shows_answer_and_citations(mocker) -> None:
    post = _mock_post(mocker, json=_ANSWER)

    page = _submit("Zaman aşımı kaç yıl?")

    assert not page.exception
    shown = [m.value for m in page.markdown]
    assert shown == ["İki yıl (Kasko C.10).", "- **Kasko C.10** — Zamanaşımı"]
    assert post.call_args.args[0].endswith("/ask")
    assert post.call_args.kwargs["json"] == {"question": "Zaman aşımı kaç yıl?"}


def test_page_shows_refusal_without_sources(mocker) -> None:
    refusal = {"answer": "Bulunamadı.", "citations": [], "grounded": False, "refused": True}
    _mock_post(mocker, json=refusal)

    page = _submit("Hava nasıl?")

    assert page.info[0].value == "Bulunamadı."
    assert not page.subheader and not page.warning


def test_page_warns_on_uncited_answer(mocker) -> None:
    _mock_post(mocker, json={**_ANSWER, "citations": [], "grounded": False})

    page = _submit("Soru")

    assert len(page.warning) == 1
    assert not page.subheader


def test_page_blank_question_skips_api(mocker) -> None:
    post = _mock_post(mocker, json=_ANSWER)

    page = _submit("   ")

    assert len(page.warning) == 1
    post.assert_not_called()


def test_page_shows_api_error_message(mocker) -> None:
    _mock_post(mocker, status=503, json={"detail": "Belge indeksi bulunamadı."})

    page = _submit("Soru")

    assert not page.exception
    assert page.error[0].value == "Belge indeksi bulunamadı."


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (httpx.ConnectError("x"), "ulaşılamıyor"),
        (httpx.ReadTimeout("x"), "zaman aşımına"),
    ],
)
def test_ask_api_maps_network_failures(mocker, failure, expected) -> None:
    mocker.patch("httpx.post", side_effect=failure)

    with pytest.raises(app.ApiError, match=expected):
        app.ask_api("Soru")


@pytest.mark.parametrize(
    "kwargs", [{"text": "<html>"}, {"json": {"detail": [{"msg": "x"}]}}, {"json": []}]
)
def test_ask_api_unreadable_error_body_gets_generic_message(mocker, kwargs) -> None:
    _mock_post(mocker, status=500, **kwargs)

    with pytest.raises(app.ApiError, match="HTTP 500"):
        app.ask_api("Soru")
