"""Unit tests for reading the environment."""

from __future__ import annotations

import importlib

import pytest

from pipeline import config


@pytest.mark.parametrize("value", ["abc", '"abc"', "'abc'", " abc\r"])
def test_api_key_survives_quotes_and_spaces(monkeypatch, value) -> None:
    with monkeypatch.context() as patch:
        patch.setenv("GEMINI_API_KEY", value)
        key = importlib.reload(config).GEMINI_API_KEY
    importlib.reload(config)

    assert key == "abc"
