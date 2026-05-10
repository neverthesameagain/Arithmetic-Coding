"""
Utility functions: text preprocessing, probability model, entropy, intervals.

Pipeline:
  raw text  →  clean (a–z only)  →  frequencies  →  probabilities  →  intervals
"""

from __future__ import annotations

import math
import string
from fractions import Fraction
from typing import Dict, List, Tuple

ALPHABET: str = string.ascii_lowercase  # 'a' … 'z'


# ---------------------------------------------------------------------------
# Text preprocessing
# ---------------------------------------------------------------------------

def preprocess_text(raw: str, max_chars: int | None = None) -> str:
    """
    Lowercase and keep only a–z characters.
    Optionally truncate to `max_chars` characters.
    """
    cleaned = "".join(ch for ch in raw.lower() if ch in ALPHABET)
    if max_chars is not None:
        cleaned = cleaned[:max_chars]
    return cleaned


def load_text_file(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        return fh.read()


def save_cleaned_text(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


# ---------------------------------------------------------------------------
# Probability model
# ---------------------------------------------------------------------------

def compute_frequencies(text: str) -> Dict[str, int]:
    """Count how many times each letter a–z appears in text."""
    counts: Dict[str, int] = {ch: 0 for ch in ALPHABET}
    for ch in text:
        if ch in counts:
            counts[ch] += 1
    return counts


def compute_probabilities(freq: Dict[str, int]) -> Dict[str, float]:
    """
    Normalise raw counts to probabilities.

    Letters with zero count get probability 0.
    Note: arithmetic coding requires non-zero probability for every symbol that
    may appear in the text.  Since we only encode characters actually present
    in `text`, zero-count letters are never encoded and their empty intervals
    are never entered.
    """
    total = sum(freq.values())
    if total == 0:
        raise ValueError("Text is empty — cannot compute probabilities.")
    return {sym: freq[sym] / total for sym in ALPHABET}


def compute_entropy(probs: Dict[str, float]) -> float:
    """Shannon entropy H(X) = -Σ p log₂ p  (bits per symbol)."""
    return -sum(p * math.log2(p) for p in probs.values() if p > 0)


# ---------------------------------------------------------------------------
# Cumulative intervals for arithmetic coding
# ---------------------------------------------------------------------------

def build_cumulative_intervals(freq: Dict[str, int]) -> Dict[str, Tuple[Fraction, Fraction]]:
    """
    Assign each letter a half-open subinterval of [0, 1) proportional to its
    frequency.  Exact Fraction arithmetic avoids floating-point errors.

    Example (3 letters, counts a=2, b=1, c=1):
      a → [0,   1/2)
      b → [1/2, 3/4)
      c → [3/4, 1  )
    """
    # Only include letters that actually appear; skip zero-count letters so
    # their interval width is exactly 0 and they never interfere.
    total = sum(freq[s] for s in ALPHABET if freq[s] > 0)
    if total == 0:
        raise ValueError("All letter counts are zero.")

    low = Fraction(0)
    intervals: Dict[str, Tuple[Fraction, Fraction]] = {}
    for sym in ALPHABET:
        width = Fraction(freq[sym], total)
        high = low + width
        intervals[sym] = (low, high)
        low = high
    return intervals


def describe_intervals(intervals: Dict[str, Tuple[Fraction, Fraction]]) -> List[str]:
    """Return pretty-printed interval rows (float view for readability)."""
    rows = []
    for sym in ALPHABET:
        lo, hi = intervals[sym]
        if lo == hi:
            continue  # skip zero-width (unused) letters
        rows.append(f"  '{sym}' : [{float(lo):.8f}, {float(hi):.8f})")
    return rows
