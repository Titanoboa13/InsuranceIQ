"""HTTP client shared by the Streamlit pages; every failure becomes a readable ApiError."""

from __future__ import annotations

from typing import Any

import httpx

from pipeline import config

# Generation usually takes a few seconds; allow for provider retries before giving up.
_REQUEST_TIMEOUT_SECONDS = 60.0


class ApiError(Exception):
    """A failed API call, carrying a Turkish message that is safe to show."""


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


def _checked(response: httpx.Response) -> httpx.Response:
    """Pass a successful response through; raise ApiError for any other."""
    if not response.is_success:
        raise ApiError(_error_detail(response))
    return response


def _post(path: str, body: dict[str, Any]) -> httpx.Response:
    """POST JSON to the API, mapping network failures to ApiError."""
    try:
        response = httpx.post(
            f"{config.API_BASE_URL}{path}", json=body, timeout=_REQUEST_TIMEOUT_SECONDS
        )
    except httpx.TimeoutException as exc:
        raise ApiError("Yanıt zaman aşımına uğradı. Lütfen tekrar deneyin.") from exc
    except httpx.HTTPError as exc:
        raise ApiError("API'ye ulaşılamıyor. Servisin çalıştığından emin olun.") from exc
    return _checked(response)


def ask_api(question: str) -> dict:
    """Send a question to the InsuranceIQ API and return the parsed response.

    Args:
        question: The user's question.

    Returns:
        The decoded `/ask` JSON response.

    Raises:
        ApiError: If the API is unreachable, times out, or returns an error status.
    """
    return _post("/ask", {"question": question}).json()


def send_feedback(request_id: str, helpful: bool) -> None:
    """Report whether an answer helped.

    Raises:
        ApiError: If the vote could not be stored.
    """
    _post("/feedback", {"request_id": request_id, "helpful": helpful})


def fetch_metrics(days: int) -> list[dict]:
    """Return the usage log of the last ``days`` days.

    Raises:
        ApiError: If the API is unreachable, times out, or returns an error status.
    """
    try:
        response = httpx.get(
            f"{config.API_BASE_URL}/metrics",
            params={"days": days},
            timeout=_REQUEST_TIMEOUT_SECONDS,
        )
    except httpx.HTTPError as exc:
        raise ApiError("API'ye ulaşılamıyor. Servisin çalıştığından emin olun.") from exc
    return _checked(response).json()
