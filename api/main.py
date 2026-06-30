"""Serving — FastAPI application.

Responsibility (CLAUDE.md Section 5, Serving): expose `/health` and `/ask`
(question → grounded Turkish answer + citations). Input is validated/sanitized at
this boundary (CLAUDE.md Section 8) before reaching the pipeline; API keys are read
from the environment only.

NOTE: This is a skeleton — endpoint bodies are TODO and contain no business logic.
"""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from pipeline import config

app = FastAPI(
    title="InsuranceIQ API",
    description="Grounded RAG Q&A over SEDDK Turkish insurance general conditions.",
    version="0.1.0",
)


class AskRequest(BaseModel):
    """Request body for `/ask`.

    Attributes:
        question: The user's insurance question (length-capped).
    """

    question: str = Field(..., min_length=1, max_length=2000)


class Citation(BaseModel):
    """A single source citation (ADR-2).

    Attributes:
        document: Source document name.
        article_id: Source article identifier (e.g. "A.1").
        title: Article/section title.
    """

    document: str
    article_id: str
    title: str


class AskResponse(BaseModel):
    """Response body for `/ask`.

    Attributes:
        answer: Grounded Turkish answer (or refusal).
        citations: Source articles the answer relied on.
        grounded: Whether the answer cleared the grounding contract.
    """

    answer: str
    citations: list[Citation]
    grounded: bool


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe.

    Returns:
        A small status payload.
    """
    # TODO: optionally verify index availability.
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    """Answer a grounded insurance question.

    Args:
        request: Validated question payload.

    Returns:
        A grounded answer with citations, or a clean refusal (ADR-3).
    """
    # TODO: guardrails → retrieve → build context → generate → post-guardrails.
    raise NotImplementedError


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=config.API_HOST, port=config.API_PORT)
