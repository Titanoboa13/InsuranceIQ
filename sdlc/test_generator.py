"""Module 3 — AI-SDLC: automated unit-test generation.

Responsibility (CLAUDE.md Section 5, Module 3): demonstrate LLM-assisted software
development lifecycle by using an LLM to generate a pytest unit-test file for a
target module. This illustrates AI-in-the-SDLC; the generated tests are reviewed
before use, and (per Section 9) production tests mock all Gemini calls.

NOTE: This is a skeleton — function bodies are TODO and contain no business logic.
"""

from __future__ import annotations

from pathlib import Path


def read_module_source(module_path: Path) -> str:
    """Read the source of the target module to be tested.

    Args:
        module_path: Path to the Python module.

    Returns:
        The module's source code as text.
    """
    # TODO: read file contents.
    raise NotImplementedError


def build_test_generation_prompt(module_source: str) -> str:
    """Build the LLM prompt that requests pytest unit tests.

    Args:
        module_source: Source code of the target module.

    Returns:
        The prompt string instructing the model to emit mockable pytest tests.
    """
    # TODO: assemble prompt (request deterministic, mocked, no-network tests).
    raise NotImplementedError


def generate_tests(module_path: Path) -> str:
    """Generate pytest source for the target module via an LLM.

    Args:
        module_path: Path to the module under test.

    Returns:
        The generated pytest file content.
    """
    # TODO: read source → build prompt → call LLM → return test code.
    raise NotImplementedError


def write_test_file(test_code: str, output_path: Path) -> Path:
    """Persist generated test code to disk.

    Args:
        test_code: The generated pytest source.
        output_path: Destination path for the test file.

    Returns:
        The path written.
    """
    # TODO: write file; validate it parses.
    raise NotImplementedError


if __name__ == "__main__":
    # TODO: wire CLI entrypoint (target module → generated test file).
    raise NotImplementedError
