"""Serving — FastAPI application.

Responsibility (CLAUDE.md Section 5, Serving): expose `/health` and `/ask`
(question → grounded Turkish answer + citations). Input is validated/sanitized at
this boundary (CLAUDE.md Section 8) before reaching the pipeline; API keys are read
from the environment only.

This layer stays deliberately thin: every grounding, refusal and citation rule lives in
:func:`pipeline.guardrails.answer_with_guardrails`, the same entrypoint the evaluator
scores. The API therefore cannot drift from the behaviour the evaluation measures.
"""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, StringConstraints

from pipeline import config
from pipeline.generator import GeneratedAnswer
from pipeline.guardrails import answer_with_guardrails
from pipeline.vector_store import StaleIndexError

logger = logging.getLogger(__name__)

# Hard reject above this size, so oversized bodies never reach the pipeline. It is looser
# than MAX_QUERY_CHARS on purpose: the input guardrail truncates moderately long
# questions instead of rejecting them.
_MAX_REQUEST_CHARS = 2000

# Client-facing errors. Fixed Turkish strings: provider error text is never forwarded, as
# it can expose internals.
_NOT_CONFIGURED_DETAIL = "Servis yapılandırılmamış: GEMINI_API_KEY tanımlı değil."
_NO_INDEX_DETAIL = (
    "Belge indeksi yok veya güncel değil. Önce `python -m pipeline.ingest --rebuild` "
    "çalıştırılmalı."
)
_UPSTREAM_DETAIL = "Yanıt şu anda üretilemiyor. Lütfen daha sonra tekrar deneyin."

app = FastAPI(
    title="InsuranceIQ API",
    description="Grounded RAG Q&A over SEDDK Turkish insurance general conditions.",
    version="0.1.0",
)


class AskRequest(BaseModel):
    """Request body for `/ask`.

    Attributes:
        question: The user's insurance question (trimmed, non-blank, length-capped).
    """

    question: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True, min_length=1, max_length=_MAX_REQUEST_CHARS
        ),
    ]


class Citation(BaseModel):
    """A single source citation (ADR-2).

    Attributes:
        document: Source document name (insurance domain, e.g. "Kasko").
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
        grounded: True only for a non-refusal answer with at least one resolved citation.
            ADR-2 treats an uncited answer as low-confidence, so it is not "grounded".
        refused: True when the system declined to answer (ADR-3). Kept separate from
            ``grounded`` so clients can tell a refusal from an uncited answer.
    """

    answer: str
    citations: list[Citation]
    grounded: bool
    refused: bool


def _to_response(result: GeneratedAnswer) -> AskResponse:
    """Map the pipeline's result onto the public response schema."""
    citations = [
        Citation(
            document=source.get("document_type", ""),
            article_id=source.get("article_id", ""),
            title=source.get("title", ""),
        )
        for source in result.sources
    ]
    return AskResponse(
        answer=result.answer,
        citations=citations,
        grounded=bool(citations) and not result.refused,
        refused=result.refused,
    )


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe that also reports whether the FAISS index is present.

    The status stays "ok" without an index: the process is alive, it just needs
    ingestion, and restarting it would not help.

    Returns:
        A small status payload.
    """
    index_exists = (config.FAISS_INDEX_PATH / "index.faiss").exists()
    return {"status": "ok", "index": "available" if index_exists else "missing"}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    """Answer a grounded insurance question.

    Declared with ``def`` rather than ``async def`` because the pipeline is blocking;
    FastAPI then runs it in a worker thread and the event loop stays responsive.

    Args:
        request: Validated question payload.

    Returns:
        A grounded answer with citations, or a clean refusal (ADR-3).

    Raises:
        HTTPException: 503 if the key or a usable index is missing, 502 if the pipeline fails.
    """
    if not config.GEMINI_API_KEY:
        raise HTTPException(status_code=503, detail=_NOT_CONFIGURED_DETAIL)

    try:
        result = answer_with_guardrails(request.question)
    except (FileNotFoundError, StaleIndexError) as exc:
        logger.error("FAISS index is missing or stale; run ingestion with --rebuild.")
        raise HTTPException(status_code=503, detail=_NO_INDEX_DETAIL) from exc
    except Exception as exc:  # noqa: BLE001 — boundary: map any failure to a clean 502.
        # Only the type at ERROR level: provider messages may echo the user's question
        # (CLAUDE.md Section 8). The traceback is available at DEBUG.
        logger.error("Pipeline failed: %s", type(exc).__name__)
        logger.debug("Pipeline failure details", exc_info=True)
        raise HTTPException(status_code=502, detail=_UPSTREAM_DETAIL) from exc

    return _to_response(result)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=config.API_HOST, port=config.API_PORT)
