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

import streamlit as st

from pipeline import config
from ui import monitoring
from ui.api_client import ApiError, ask_api, send_feedback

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


def _vote(request_id: str, helpful: bool) -> None:
    """Send a vote; runs before the page reruns, so the page already shows its outcome."""
    try:
        send_feedback(request_id, helpful)
    except ApiError as exc:
        st.session_state["vote_error"] = str(exc)
    else:
        st.session_state["voted_for"] = request_id


def render_feedback(request_id: str | None) -> None:
    """Ask whether the answer helped, once per answer.

    Args:
        request_id: The id from `/ask`; None if the request was not logged, in which case
            there is nothing to attach a vote to.
    """
    if request_id is None:
        return
    if st.session_state.get("voted_for") == request_id:
        st.caption("Geri bildiriminiz kaydedildi, teşekkürler.")
        return

    st.caption("Bu yanıt yararlı oldu mu?")
    yes, no, _ = st.columns([1, 1, 3])
    yes.button("Yararlı", on_click=_vote, args=(request_id, True), use_container_width=True)
    no.button("Yararsız", on_click=_vote, args=(request_id, False), use_container_width=True)
    if error := st.session_state.pop("vote_error", None):
        st.error(error)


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

    if submitted:
        st.session_state.pop("result", None)
        if not question.strip():
            st.warning("Lütfen bir soru girin.")
            return
        try:
            with st.spinner("Belgeler inceleniyor…"):
                st.session_state["result"] = ask_api(question)
        except ApiError as exc:
            st.error(str(exc))
            return

    # Kept in the session because pressing a feedback button reruns the whole page.
    result = st.session_state.get("result")
    if result:
        render_result(result)
        render_feedback(result.get("request_id"))


def main() -> None:
    """Run the page chosen in the sidebar."""
    ask_page = st.Page(render, title="Soru sor", icon="📄", default=True)
    monitoring_page = st.Page(
        monitoring.render, title="İzleme paneli", icon="📊", url_path="izleme"
    )
    st.navigation([ask_page, monitoring_page]).run()


if __name__ == "__main__":
    main()
