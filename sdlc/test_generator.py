"""Module 3 — AI-SDLC: automated unit-test generation (CLAUDE.md Section 5).

Demonstrates an LLM in the development lifecycle, with the human kept in the loop: the
model drafts a pytest file for a module, this script checks the draft without executing
it, and a developer reviews and runs it before committing.

    python -m sdlc.test_generator pipeline/text_utils.py
    # read tests/generated/test_text_utils_generated.py, then:
    python -m pytest tests/generated

The draft is never run automatically. Generated code is untrusted until someone has read
it, and a draft that passes proves little by itself: a model that misreads the code writes
tests that confirm the misreading.
"""

from __future__ import annotations

import argparse
import ast
import logging
import re
import sys
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from pipeline import config
from pipeline.generator import get_generation_model, message_text

logger = logging.getLogger(__name__)

OUTPUT_DIR: Path = config.PROJECT_ROOT / "tests" / "generated"

# One retry with the problem spelled out fixes most drafts; more would only burn quota.
_MAX_ATTEMPTS = 2

# Unit tests must not reach the network or start processes (CLAUDE.md Section 9). This
# catches accidents; it is not a sandbox, which is why a human reads the file first.
_FORBIDDEN_IMPORTS = frozenset(
    {"socket", "subprocess", "requests", "httpx", "urllib", "google", "langchain_google_genai"}
)

_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)

SYSTEM_PROMPT = """You write pytest unit tests for Python modules.

Rules:
1. Reply with one Python code block containing a complete test file and nothing else.
2. Import the functions under test from the module path given by the user.
3. Tests must be deterministic and offline: no network, no API keys, no real files outside
   pytest's tmp_path, no sleeping. Mock external calls with the pytest-mock `mocker` fixture.
4. Assert only behaviour that follows from the source code. Work out every expected value
   from the code step by step; never guess.
5. Test behaviour, not implementation: normal cases, edge cases and error cases. Prefer few
   meaningful tests over many trivial ones, and use descriptive test names."""


class InvalidTestCodeError(ValueError):
    """The model's draft is not an acceptable test file."""


def module_import_path(module_path: Path) -> str:
    """Return the dotted import path of a module inside the project.

    Raises:
        ValueError: If the file is not a Python module inside the project. Its source is
            sent to the LLM provider, so arbitrary files must not be accepted.
    """
    resolved = module_path.resolve()
    if resolved.suffix != ".py" or not resolved.is_relative_to(config.PROJECT_ROOT):
        raise ValueError(f"{module_path} is not a Python module inside the project.")
    return ".".join(resolved.relative_to(config.PROJECT_ROOT).with_suffix("").parts)


def build_test_generation_prompt(module_source: str, import_path: str) -> str:
    """Build the request for one module: where to import it from, and its source."""
    return f"Module: {import_path}\n\n```python\n{module_source}\n```\n\nWrite the test file."


def extract_code(reply: str) -> str:
    """Return the code of the reply's first code block, or the whole reply if it has none."""
    match = _CODE_BLOCK_RE.search(reply)
    return (match.group(1) if match else reply).strip() + "\n"


def validate_test_code(code: str, import_path: str) -> None:
    """Check a draft without running it.

    Raises:
        InvalidTestCodeError: If the draft does not parse, contains no tests, does not
            import the module under test, or imports something a unit test must not use.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise InvalidTestCodeError(f"syntax error in line {exc.lineno}: {exc.msg}") from exc

    imported: set[str] = set()
    has_test = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
            imported.update(f"{node.module}.{alias.name}" for alias in node.names)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            has_test = has_test or node.name.startswith("test_")

    if not has_test:
        raise InvalidTestCodeError("no test functions found")
    if import_path not in imported:
        raise InvalidTestCodeError(f"the module under test, {import_path}, is not imported")
    forbidden = sorted({name.split(".")[0] for name in imported} & _FORBIDDEN_IMPORTS)
    if forbidden:
        raise InvalidTestCodeError(f"forbidden imports: {', '.join(forbidden)}")


def generate_tests(module_path: Path) -> str:
    """Ask the LLM for a test file and return the first draft that passes validation.

    Args:
        module_path: The module to test, inside the project.

    Raises:
        InvalidTestCodeError: If no attempt produced an acceptable draft.
    """
    import_path = module_import_path(module_path)
    source = module_path.read_text(encoding="utf-8")
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=build_test_generation_prompt(source, import_path)),
    ]
    model = get_generation_model()
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        response = model.invoke(messages)
        code = extract_code(message_text(response))
        try:
            validate_test_code(code, import_path)
            return code
        except InvalidTestCodeError as exc:
            logger.warning("Draft %d of %d rejected: %s", attempt, _MAX_ATTEMPTS, exc)
            problem = exc
            messages += [
                response,
                HumanMessage(content=f"Rejected: {exc}. Send the corrected complete file."),
            ]
    raise InvalidTestCodeError(f"no valid draft after {_MAX_ATTEMPTS} attempts: {problem}")


def write_test_file(test_code: str, module_path: Path, output_dir: Path = OUTPUT_DIR) -> Path:
    """Write a draft next to the other generated tests, marked as unreviewed.

    Raises:
        FileExistsError: If the file exists. It may hold a developer's corrections.
    """
    output_path = output_dir / f"test_{module_path.stem}_generated.py"
    output_dir.mkdir(parents=True, exist_ok=True)
    header = f"# Drafted by sdlc/test_generator.py from {module_path.name}. NOT REVIEWED YET.\n"
    with output_path.open("x", encoding="utf-8") as file:
        file.write(header + test_code)
    return output_path


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint. Makes one or two live Gemini calls. Returns the exit code."""
    parser = argparse.ArgumentParser(description="Draft pytest tests for a module with an LLM.")
    parser.add_argument("module", type=Path, help="e.g. pipeline/text_utils.py")
    args = parser.parse_args(argv)
    try:
        path = write_test_file(generate_tests(args.module), args.module)
    except (InvalidTestCodeError, FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"No test file written: {exc}", file=sys.stderr)
        return 1
    print(f"Draft written to {path}\nReview it, then run: python -m pytest {path}")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    sys.exit(main())
