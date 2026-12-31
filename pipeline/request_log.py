"""Usage log behind the monitoring page: how the system behaves, never what was asked.

One SQLite row per question: when, how long, outcome, cited articles, tokens and cost. The
question and the answer are deliberately NOT stored, because people may put personal data in
them (CLAUDE.md Section 8). SQLite is part of Python and enough for one API process.

Logging must never cost a user their answer, so write failures are logged and swallowed.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

from pipeline import config
from pipeline.generator import GeneratedAnswer, estimate_cost_usd

logger = logging.getLogger(__name__)

# Newest rows returned to the monitoring page, so its response stays small.
MAX_ROWS = 10_000

_SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    latency_seconds REAL NOT NULL,
    outcome TEXT NOT NULL,
    sources TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    model TEXT NOT NULL,
    helpful INTEGER
)
"""


@contextmanager
def _open_log() -> Iterator[sqlite3.Connection]:
    """Open the log, creating it on first use; commit on success and always close."""
    config.REQUEST_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(config.REQUEST_LOG_PATH)
    try:
        with connection:
            connection.execute(_SCHEMA)
            yield connection
    finally:
        connection.close()


def _outcome(result: GeneratedAnswer | None) -> str:
    """Name what the user got: an answer with sources, one without, a refusal, or an error."""
    if result is None:
        return "error"
    if result.refused:
        return "refused"
    return "answered" if result.sources else "uncited"


def record_request(result: GeneratedAnswer | None, latency_seconds: float) -> str | None:
    """Log one question.

    Args:
        result: The pipeline's result, or None if it failed.
        latency_seconds: Time the user waited for the pipeline.

    Returns:
        A random id the client can attach feedback to, or None if logging failed.
    """
    request_id = uuid.uuid4().hex
    sources = [f"{s['document_type']} {s['article_id']}" for s in result.sources] if result else []
    input_tokens = result.input_tokens if result else 0
    output_tokens = result.output_tokens if result else 0
    row = (
        request_id,
        datetime.now(timezone.utc).isoformat(timespec="seconds"),
        latency_seconds,
        _outcome(result),
        json.dumps(sources, ensure_ascii=False),
        input_tokens,
        output_tokens,
        estimate_cost_usd(input_tokens, output_tokens),
        config.GEMINI_GENERATION_MODEL,
    )
    try:
        with _open_log() as log:
            log.execute("INSERT INTO requests VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)", row)
    except (OSError, sqlite3.Error) as exc:
        logger.warning("Could not log the request (%s).", type(exc).__name__)
        return None
    return request_id


def record_feedback(request_id: str, helpful: bool) -> bool:
    """Store whether an answer helped; a later vote replaces an earlier one.

    Returns:
        False if no such request exists.
    """
    with _open_log() as log:
        cursor = log.execute(
            "UPDATE requests SET helpful = ? WHERE id = ?", (int(helpful), request_id)
        )
        return cursor.rowcount == 1


def read_requests(days: int) -> list[dict]:
    """Return the requests of the last ``days`` days, newest first.

    Ids are left out: whoever holds one can vote on that answer.
    """
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
    with _open_log() as log:
        log.row_factory = sqlite3.Row
        rows = log.execute(
            "SELECT created_at, latency_seconds, outcome, sources, input_tokens, output_tokens,"
            " cost_usd, model, helpful FROM requests WHERE created_at >= ?"
            " ORDER BY created_at DESC LIMIT ?",
            (since, MAX_ROWS),
        ).fetchall()
    return [
        {
            **dict(row),
            "sources": json.loads(row["sources"]),
            "helpful": None if row["helpful"] is None else bool(row["helpful"]),
        }
        for row in rows
    ]
