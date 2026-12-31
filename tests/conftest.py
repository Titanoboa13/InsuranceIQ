"""Shared fixtures."""

from __future__ import annotations

import pytest

from pipeline import config


@pytest.fixture(autouse=True)
def _temporary_request_log(monkeypatch, tmp_path) -> None:
    """Keep tests from writing to the usage log of a real installation."""
    monkeypatch.setattr(config, "REQUEST_LOG_PATH", tmp_path / "request_log.sqlite3")
