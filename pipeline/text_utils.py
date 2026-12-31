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
    }
)


def turkish_fold(text: str) -> str:
    """Case- and diacritic-fold Turkish text to a stable ASCII form.

    Makes "İSTANBUL" == "istanbul" and "YIL" == "yıl", which ``str.casefold`` does not.
    """
    return text.translate(_TURKISH_FOLD).lower()
