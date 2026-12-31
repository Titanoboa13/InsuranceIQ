"""Turkish-aware text folding shared by retrieval, guardrails and evaluation."""

from __future__ import annotations

# The hard case is the dotted/dotless i: ``str.casefold`` turns "İ" into "i̇" (i +
# combining dot) and leaves "ı" as "ı", so İ/ı/I/i would NOT compare equal. Every
# i-variant, and the other Turkish-specific letters, is mapped to one ASCII form BEFORE
# ``str.lower`` (lowering "İ" first would reintroduce the combining-dot problem).
_TURKISH_FOLD = str.maketrans(
    {
        "İ": "i", "I": "i", "ı": "i",
        "Ş": "s", "ş": "s",
        "Ğ": "g", "ğ": "g",
        "Ü": "u", "ü": "u",
        "Ö": "o", "ö": "o",
        "Ç": "c", "ç": "c",
        # Circumflexes are optional in modern spelling ("hâlinde" / "halinde").
        "Â": "a", "â": "a", "Î": "i", "î": "i", "Û": "u", "û": "u",
    }
)


def turkish_fold(text: str) -> str:
    """Case- and diacritic-fold Turkish text to a stable ASCII form.

    Makes "İSTANBUL" == "istanbul" and "YIL" == "yıl", which ``str.casefold`` does not.
    """
    return text.translate(_TURKISH_FOLD).lower()


# Ends the heading line that ingestion repeats on later slices of a clause or annex.
# ``append_slice`` removes that line again when it joins neighbouring slices.
CONTINUATION_SUFFIX = " (devamı)"

# Shortest repeated text accepted as the overlap of two neighbouring slices. Shorter
# matches can be coincidence, and removing them would delete official wording.
_MIN_OVERLAP_CHARS = 20


def append_slice(text: str, next_text: str) -> str:
    """Append the slice that directly follows ``text``, without repeating the overlap."""
    heading, _, rest = next_text.partition("\n")
    if heading.endswith(CONTINUATION_SUFFIX):
        next_text = rest
    for size in range(min(len(text), len(next_text)), _MIN_OVERLAP_CHARS - 1, -1):
        if text.endswith(next_text[:size]):
            return text + next_text[size:]
    return f"{text}\n{next_text}"
