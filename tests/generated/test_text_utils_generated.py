# Drafted by sdlc/test_generator.py from text_utils.py. Reviewed by hand; only the
# return annotations were corrected.
from __future__ import annotations

import pytest

from pipeline.text_utils import (
    CONTINUATION_SUFFIX,
    append_slice,
    turkish_fold,
)


@pytest.mark.parametrize(
    "input_text, expected",
    [
        # Turkish dotted/dotless i variants
        ("İ", "i"),
        ("I", "i"),
        ("ı", "i"),
        ("i", "i"),
        # Turkish cedilla and breve variants
        ("Ş", "s"),
        ("ş", "s"),
        ("Ğ", "g"),
        ("ğ", "g"),
        # Turkish diaeresis variants
        ("Ü", "u"),
        ("ü", "u"),
        ("Ö", "o"),
        ("ö", "o"),
        # Turkish cedilla variants
        ("Ç", "c"),
        ("ç", "c"),
        # Circumflex variants
        ("Â", "a"),
        ("â", "a"),
        ("Î", "i"),
        ("î", "i"),
        ("Û", "u"),
        ("û", "u"),
        # Mixed words and case preservation handled by .lower() at the end
        ("İSTANBUL", "istanbul"),
        ("YIL", "yil"),
        ("ağaç", "agac"),
        ("Şişli", "sisli"),
        ("hâlinde", "halinde"),
        # Plain ASCII text remains unchanged
        ("hello world", "hello world"),
        # Empty string
        ("", ""),
    ],
)
def test_turkish_fold(input_text: str, expected: str) -> None:
    assert turkish_fold(input_text) == expected


def test_append_slice_with_continuation_suffix() -> None:
    text = "First slice text."
    # heading ends with CONTINUATION_SUFFIX, so it gets stripped (rest is taken)
    next_text = f"Madde 1{CONTINUATION_SUFFIX}\nSecond slice text."
    # Since there is no character overlap of length >= 20, it falls back to joining with "\n"
    result = append_slice(text, next_text)
    assert result == "First slice text.\nSecond slice text."


def test_append_slice_with_valid_overlap() -> None:
    # Overlap must be at least _MIN_OVERLAP_CHARS (20 characters)
    overlap = "This is a very long overlapping text segment that exceeds twenty chars."
    text = f"Prefix text. {overlap}"
    next_text = f"{overlap} Suffix text."

    result = append_slice(text, next_text)
    # text ends with overlap, next_text starts with overlap of size len(overlap).
    # append_slice should return text + next_text[size:]
    expected = f"Prefix text. {overlap} Suffix text."
    assert result == expected


def test_append_slice_with_too_short_overlap() -> None:
    # Overlap is less than 20 characters (e.g., 10 chars)
    overlap = "short overlap"
    assert len(overlap) < 20

    text = f"Some text {overlap}"
    next_text = f"{overlap} other text"

    # Because overlap is < 20 chars, the loop range(min(len(text), len(next_text)), 19, -1)
    # will not find a match >= 20, falling back to f"{text}\n{next_text}"
    result = append_slice(text, next_text)
    assert result == f"{text}\n{next_text}"


def test_append_slice_with_continuation_and_overlap() -> None:
    overlap = "This is a very long overlapping text segment that exceeds twenty chars."
    text = f"Base text {overlap}"

    # next_text has heading with CONTINUATION_SUFFIX AND an overlapping body
    next_text = f"Annex Heading{CONTINUATION_SUFFIX}\n{overlap} extra text."

    result = append_slice(text, next_text)
    expected = f"Base text {overlap} extra text."
    assert result == expected
