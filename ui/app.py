"""Serving — Streamlit demo UI.

Responsibility (CLAUDE.md Section 5, Serving): a clean Q&A interface that calls the
FastAPI `/ask` endpoint (or the pipeline directly) and renders the Turkish answer
with its citations. This is a demo surface, not the production frontend (Section 3).
API keys/URLs are read from the environment only (Section 8).

NOTE: This is a skeleton — function bodies are TODO and contain no business logic.
"""

from __future__ import annotations

from pipeline import config


def ask_api(question: str) -> dict:
    """Send a question to the InsuranceIQ API and return the parsed response.

    Args:
        question: The user's question.

    Returns:
        The decoded `/ask` JSON response.
    """
    # TODO: POST to f"{config.API_BASE_URL}/ask"; handle errors/timeouts.
    raise NotImplementedError


def render() -> None:
    """Render the Streamlit Q&A page (title, input, answer + citations)."""
    # TODO: build Streamlit layout; call ask_api; display answer + citations.
    raise NotImplementedError


if __name__ == "__main__":
    render()
