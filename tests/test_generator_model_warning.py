"""The retired-model warning must recognise names with the "models/" prefix."""

from __future__ import annotations

import logging

import pytest

from pipeline import config, generator


@pytest.mark.parametrize(
    ("model", "warns"),
    [
        ("models/gemini-1.5-flash", True),
        ("gemini-1.5-flash", True),
        ("models/gemini-2.5-flash", True),
        ("models/gemini-3.5-flash-lite", False),
    ],
)
def test_retired_model_warning(model, warns, mocker, monkeypatch, caplog) -> None:
    mocker.patch.object(generator, "ChatGoogleGenerativeAI")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test")
    monkeypatch.setattr(config, "GEMINI_GENERATION_MODEL", model)

    with caplog.at_level(logging.WARNING):
        generator.get_generation_model()

    assert ("retired" in caplog.text) is warns
