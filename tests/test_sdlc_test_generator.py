"""Tests for the AI-SDLC test generator (offline: the model is a stand-in)."""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from pipeline import config
from sdlc import test_generator as generator

_MODULE = config.PROJECT_ROOT / "pipeline" / "text_utils.py"
_GOOD = "from pipeline.text_utils import turkish_fold\n\n\ndef test_fold():\n    assert turkish_fold('I') == 'i'\n"


@pytest.fixture
def model(mocker):
    """Stand-in chat model; set ``model.invoke.side_effect`` to its replies."""
    fake = mocker.Mock()
    mocker.patch.object(generator, "get_generation_model", return_value=fake)
    return fake


@pytest.mark.parametrize(
    ("code", "problem"),
    [
        ("def test_x(:\n    pass", "syntax error"),
        ("from pipeline.text_utils import turkish_fold", "no test functions"),
        ("def test_x():\n    assert True", "not imported"),
        ("import socket\n" + _GOOD, "forbidden imports: socket"),
        ("from urllib import request\n" + _GOOD, "forbidden imports: urllib"),
    ],
)
def test_unacceptable_drafts_are_rejected(code, problem) -> None:
    with pytest.raises(generator.InvalidTestCodeError, match=problem):
        generator.validate_test_code(code, "pipeline.text_utils")


@pytest.mark.parametrize(
    "imports",
    ["import pipeline.text_utils", "from pipeline import text_utils", "from pipeline.text_utils import x"],
)
def test_every_way_of_importing_the_module_is_accepted(imports) -> None:
    generator.validate_test_code(f"{imports}\ndef test_x(): pass", "pipeline.text_utils")


def test_rejected_draft_is_retried_with_the_reason(model) -> None:
    model.invoke.side_effect = [AIMessage("```python\ndef broken(\n```"), AIMessage(f"```python\n{_GOOD}```")]

    assert generator.generate_tests(_MODULE) == _GOOD
    assert "syntax error" in model.invoke.call_args.args[0][-1].content


def test_gives_up_after_the_last_attempt(model) -> None:
    model.invoke.side_effect = [AIMessage("sorry")] * 2

    with pytest.raises(generator.InvalidTestCodeError, match="after 2 attempts"):
        generator.generate_tests(_MODULE)


@pytest.mark.parametrize("name", ["module.py", ".env"])
def test_files_outside_the_project_or_not_python_are_never_sent(name, tmp_path, model) -> None:
    path = tmp_path / name if name.endswith(".py") else config.PROJECT_ROOT / name

    with pytest.raises(ValueError, match="not a Python module"):
        generator.generate_tests(path)
    model.invoke.assert_not_called()


def test_existing_file_is_not_overwritten(tmp_path) -> None:
    path = generator.write_test_file(_GOOD, Path("text_utils.py"), tmp_path)
    assert "NOT REVIEWED" in path.read_text(encoding="utf-8")

    with pytest.raises(FileExistsError):
        generator.write_test_file("other", Path("text_utils.py"), tmp_path)
