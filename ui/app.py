"""Serving — Streamlit demo UI.

Responsibility (CLAUDE.md Section 5, Serving): a clean Q&A interface that calls the
FastAPI `/ask` endpoint and renders the Turkish answer with its citations. This is a
demo surface, not the production frontend (Section 3). The API URL is read from the
environment only (Section 8); the UI never needs the Gemini key.

Run from the repository root with ``python -m streamlit run ui/app.py``. The ``-m`` form
matters: it puts the root on ``sys.path``, whereas the bare ``streamlit`` command adds
only ``ui/`` and ``import pipeline`` then fails.
"""

from __future__ import annotations

import httpx
import streamlit as st

from pipeline import config

# Generation usually takes a few seconds; allow for provider retries before giving up.
_REQUEST_TIMEOUT_SECONDS = 60.0


class ApiError(Exception):
    """A failed `/ask` call, carrying a Turkish message that is safe to show."""


def _error_detail(response: httpx.Response) -> str:
    """Return the API's own error message, or a generic one if it has none."""
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    # FastAPI sends a list for validation errors; only plain strings are user-readable.
    if isinstance(detail, str):
        return detail
    return f"API beklenmeyen bir yanıt döndürdü (HTTP {response.status_code})."


def ask_api(question: str) -> dict:
    """Send a question to the InsuranceIQ API and return the parsed response.

    Args:
        question: The user's question.

    Returns:
        The decoded `/ask` JSON response.

    Raises:
        ApiError: If the API is unreachable, times out, or returns an error status.
    """
    try:
        response = httpx.post(
            f"{config.API_BASE_URL}/ask",
            json={"question": question},
            timeout=_REQUEST_TIMEOUT_SECONDS,
        )
    except httpx.TimeoutException as exc:
        raise ApiError("Yanıt zaman aşımına uğradı. Lütfen tekrar deneyin.") from exc
    except httpx.HTTPError as exc:
        raise ApiError("API'ye ulaşılamıyor. Servisin çalıştığından emin olun.") from exc

    if response.status_code != httpx.codes.OK:
        raise ApiError(_error_detail(response))
    return response.json()


def render_result(result: dict) -> None:
    """Show one answer, keeping refusals and uncited answers visibly distinct.

    Args:
        result: The decoded `/ask` response.
    """
    if result["refused"]:
        st.info(result["answer"])
        return

    st.markdown(result["answer"])

    if not result["grounded"]:
        # ADR-2: no citation means low confidence, and the user should see that.
        st.warning("Bu yanıt için doğrulanmış bir kaynak bulunamadı; temkinli yaklaşın.")
        return

    st.subheader("Kaynaklar")
    for citation in result["citations"]:
        title = f" — {citation['title']}" if citation["title"] else ""
        st.markdown(f"- **{citation['document']} {citation['article_id']}**{title}")


def render() -> None:
    """Render the Streamlit Q&A page (title, input, answer + citations)."""
    st.set_page_config(page_title="InsuranceIQ", page_icon="📄")
    st.title("InsuranceIQ")
    st.caption(
        "Kasko, konut, sağlık, trafik ve hayat sigortası sorularını yalnızca resmi "
        "Genel Şartlar belgelerine dayanarak yanıtlar. Bilgilendirme amaçlıdır."
    )

    with st.form("ask"):
        question = st.text_area(
            "Sorunuz",
            max_chars=config.MAX_QUERY_CHARS,
            placeholder="Kasko sigortasında zaman aşımı süresi kaç yıldır?",
        )
        submitted = st.form_submit_button("Sor")

    if not submitted:
        return
    if not question.strip():
        st.warning("Lütfen bir soru girin.")
        return

    try:
        with st.spinner("Belgeler inceleniyor…"):
            result = ask_api(question)
    except ApiError as exc:
        st.error(str(exc))
        return
    render_result(result)


if __name__ == "__main__":
    render()
