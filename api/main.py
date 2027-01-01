"""Serving — FastAPI application.

Responsibility (CLAUDE.md Section 5, Serving): expose `/health` and `/ask`
(question → grounded Turkish answer + citations), plus `/feedback` and `/metrics` for the
monitoring page, `/ask/stream` and `/articles` for the web UI, and that UI itself. Input is validated/sanitized at
this boundary (CLAUDE.md Section 8) before reaching the pipeline; API keys are read
from the environment only.

This layer stays deliberately thin: every grounding, refusal and citation rule lives in
:func:`pipeline.guardrails.answer_with_guardrails`, the same entrypoint the evaluator
scores. The API therefore cannot drift from the behaviour the evaluation measures.
"""

from __future__ import annotations

import json
import logging
import math
import queue
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints

from api.rate_limit import RateLimiter
from pipeline import config, request_log
from pipeline.articles import read_article
from pipeline.generator import GeneratedAnswer
from pipeline.guardrails import answer_with_guardrails
from pipeline.index_bundle import fetch_index_if_missing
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
_LIMIT_DETAIL = "Bu demo için soru sınırına ulaşıldı. Yaklaşık {minutes} dakika sonra tekrar deneyin."
_UNKNOWN_ARTICLE_DETAIL = "Böyle bir madde bulunamadı."
_UNKNOWN_REQUEST_DETAIL = "Değerlendirilecek yanıt bulunamadı."


@asynccontextmanager
async def _lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Fetch the index before the first request; a failure stops the server visibly."""
    fetch_index_if_missing()
    yield


app = FastAPI(
    title="InsuranceIQ API",
    description="Grounded RAG Q&A over SEDDK Turkish insurance general conditions.",
    version="0.1.0",
    lifespan=_lifespan,
)


_limiter = RateLimiter(config.QUESTIONS_PER_VISITOR_HOUR, config.QUESTIONS_PER_DAY)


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
        request_id: Pass this to `/feedback`. None if the request could not be logged.
    """

    answer: str
    citations: list[Citation]
    grounded: bool
    refused: bool
    request_id: str | None


class Article(BaseModel):
    """The official text of one article.

    Attributes:
        sections: One entry per clause; a single entry for most articles.
    """

    document: str
    article_id: str
    sections: list[str]


class FeedbackRequest(BaseModel):
    """Request body for `/feedback`.

    Attributes:
        request_id: The id `/ask` returned with the answer.
        helpful: Whether the answer helped.
    """

    request_id: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]
    helpful: bool


class RequestMetrics(BaseModel):
    """One logged question, without its text (see :mod:`pipeline.request_log`)."""

    created_at: str
    latency_seconds: float
    outcome: str
    sources: list[str]
    input_tokens: int
    output_tokens: int
    cost_usd: float
    model: str
    helpful: bool | None


def _to_response(result: GeneratedAnswer, request_id: str | None) -> AskResponse:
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
        request_id=request_id,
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


def _visitor(request: Request) -> str:
    """Return the address the question came from.

    Behind a proxy it is the LAST X-Forwarded-For entry: the proxy appends that one, while
    the entries before it are whatever the client chose to send.
    """
    if config.TRUST_PROXY_HEADERS:
        forwarded = request.headers.get("x-forwarded-for", "").split(",")[-1].strip()
        if forwarded:
            return forwarded
    return request.client.host if request.client else "unknown"


def _admit(request: Request) -> None:
    """Reject a question that cannot be answered or exceeds the demo limits.

    Raises:
        HTTPException: 503 if the key is missing, 429 if a limit is reached.
    """
    if not config.GEMINI_API_KEY:
        raise HTTPException(status_code=503, detail=_NOT_CONFIGURED_DETAIL)
    wait = _limiter.check(_visitor(request))
    if wait:
        raise HTTPException(
            status_code=429,
            detail=_LIMIT_DETAIL.format(minutes=math.ceil(wait / 60)),
            headers={"Retry-After": str(math.ceil(wait))},
        )


def _answer(question: str, on_text: Callable[[str], None] | None = None) -> AskResponse:
    """Run the pipeline, log the request, and map failures to client-safe errors.

    Raises:
        HTTPException: 503 if there is no usable index, 502 if the pipeline fails.
    """
    start = time.perf_counter()
    try:
        result = answer_with_guardrails(question, on_text=on_text)
    except (FileNotFoundError, StaleIndexError) as exc:
        logger.error("FAISS index is missing or stale; run ingestion with --rebuild.")
        raise HTTPException(status_code=503, detail=_NO_INDEX_DETAIL) from exc
    except Exception as exc:  # noqa: BLE001 — boundary: map any failure to a clean 502.
        # Only the type at ERROR level: provider messages may echo the user's question
        # (CLAUDE.md Section 8). The traceback is available at DEBUG.
        logger.error("Pipeline failed: %s", type(exc).__name__)
        logger.debug("Pipeline failure details", exc_info=True)
        request_log.record_request(None, time.perf_counter() - start)
        raise HTTPException(status_code=502, detail=_UPSTREAM_DETAIL) from exc

    request_id = request_log.record_request(result, time.perf_counter() - start)
    return _to_response(result, request_id)


@app.post("/ask", response_model=AskResponse, dependencies=[Depends(_admit)])
def ask(request: AskRequest) -> AskResponse:
    """Answer a grounded insurance question, or refuse cleanly (ADR-3).

    Declared with ``def`` rather than ``async def`` because the pipeline is blocking;
    FastAPI then runs it in a worker thread and the event loop stays responsive.
    """
    return _answer(request.question)


def _stream_events(question: str) -> Iterator[str]:
    """Yield the answer as JSON lines: drafts while it is written, then one final event.

    The pipeline reports text through a callback, so it runs in its own thread and a queue
    turns the callbacks into a stream.
    """
    events: queue.Queue[dict | None] = queue.Queue()

    def work() -> None:
        try:
            response = _answer(question, lambda text: events.put({"type": "draft", "text": text}))
            events.put({"type": "final", **response.model_dump()})
        except HTTPException as exc:
            events.put({"type": "error", "detail": exc.detail})
        finally:
            events.put(None)

    threading.Thread(target=work, daemon=True).start()
    while (event := events.get()) is not None:
        yield json.dumps(event, ensure_ascii=False) + "\n"


@app.post("/ask/stream", dependencies=[Depends(_admit)])
def ask_stream(request: AskRequest) -> StreamingResponse:
    """Like `/ask`, but sends the answer while it is being written (one JSON per line).

    Citations can only be checked once the answer is complete. Until then the text is sent as
    ``draft`` events, which a client must present as unchecked and replace with the ``final``
    event (the `/ask` response). A failure after streaming began arrives as an ``error``
    event, because the HTTP status has already been sent.
    """
    return StreamingResponse(
        _stream_events(request.question),
        media_type="application/x-ndjson",
        # Proxies that buffer responses would turn the stream back into one long wait.
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@app.get("/articles/{document}/{article_id}", response_model=Article)
def article(document: str, article_id: str) -> Article:
    """Return the official text of an article, so a reader can check a citation.

    Raises:
        HTTPException: 404 if there is no such article, 503 without a usable index.
    """
    try:
        sections = read_article(document, article_id)
    except (FileNotFoundError, StaleIndexError) as exc:
        raise HTTPException(status_code=503, detail=_NO_INDEX_DETAIL) from exc
    if not sections:
        raise HTTPException(status_code=404, detail=_UNKNOWN_ARTICLE_DETAIL)
    return Article(document=document, article_id=article_id, sections=sections)


@app.post("/feedback", status_code=204, response_model=None)
def feedback(request: FeedbackRequest) -> None:
    """Store whether an answer helped its reader.

    Raises:
        HTTPException: 404 if the id belongs to no logged answer.
    """
    if not request_log.record_feedback(request.request_id, request.helpful):
        raise HTTPException(status_code=404, detail=_UNKNOWN_REQUEST_DETAIL)


@app.get("/metrics", response_model=list[RequestMetrics])
def metrics(days: Annotated[int, Query(ge=1, le=365)] = 30) -> list[dict]:
    """Return the usage log of the last ``days`` days for the monitoring page."""
    return request_log.read_requests(days)


# Mounted last: it answers every path the routes above did not.
if config.WEB_UI_PATH.is_dir():
    app.mount("/", StaticFiles(directory=config.WEB_UI_PATH, html=True), name="web")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=config.API_HOST, port=config.API_PORT)
