"""
Utility routines for text preprocessing, probability modeling, and entropy.

This module keeps the probability model explicit and educational:
frequencies → probabilities → cumulative intervals on [0, 1).

We apply Laplace (+1) smoothing so every letter a–z has strictly positive
probability. Zero probabilities would create empty intervals and break the
interval refinement algebra used by arithmetic coding.
"""

from __future__ import annotations

import math
import string
from fractions import Fraction
from typing import Dict, List, Tuple

ALPHABET: str = string.ascii_lowercase


def raw_letter_counts(text: str) -> Dict[str, int]:
    """Counts without smoothing (histogram-friendly)."""
    counts: Dict[str, int] = {ch: 0 for ch in ALPHABET}
    for ch in text:
        if ch in counts:
            counts[ch] += 1
    return counts


def preprocess_text(raw: str, max_chars: int | None = None) -> str:
    """
    Normalize input text for the letter-only model.

    Steps:
    - lowercase
    - keep only a–z (drop punctuation, digits, whitespace, etc.)

    Optionally truncate to ``max_chars`` after cleaning so experiments stay fast.
    """
    lowered = raw.lower()
    cleaned = "".join(ch for ch in lowered if ch in ALPHABET)
    if max_chars is not None:
        cleaned = cleaned[: max(0, int(max_chars))]
    return cleaned


def compute_frequencies(text: str, laplace: int = 1) -> Dict[str, int]:
    """
    Count per-letter frequencies over ``text``.

    ``laplace`` adds a pseudocount to every symbol so none are impossible.
    Default Laplace = 1 ⇒ each unseen letter still contributes mass.
    """
    counts: Dict[str, int] = {ch: laplace for ch in ALPHABET}
    for ch in text:
        counts[ch] = counts.get(ch, laplace) + 1
    return counts


def compute_probabilities(freq: Dict[str, int]) -> Dict[str, float]:
    """Normalize frequencies to probabilities that sum to 1."""
    total = sum(freq.values())
    if total <= 0:
        raise ValueError("Total frequency must be positive.")
    return {sym: freq[sym] / total for sym in ALPHABET}


def build_cumulative_intervals(freq: Dict[str, int]) -> Dict[str, Tuple[Fraction, Fraction]]:
    """
    Build disjoint half-open intervals using exact rational arithmetic.

    Each width equals freq[sym] / total_counts so every boundary is an exact
    fraction—critical for reproducible coursework demos without floating-point
    underflow when blocks grow.
    """
    total = sum(freq[s] for s in ALPHABET)
    if total <= 0:
        raise ValueError("Total frequency must be positive.")

    low = Fraction(0, 1)
    intervals: Dict[str, Tuple[Fraction, Fraction]] = {}
    for sym in ALPHABET:
        width = Fraction(freq[sym], total)
        high = low + width
        intervals[sym] = (low, high)
        low = high

    return intervals


def compute_entropy(probs: Dict[str, float]) -> float:
    """
    Shannon entropy H(X) = -Σ p(x) log2 p(x) over nonzero probabilities.

    Measured in bits per symbol for a memoryless (i.i.d.) model.
    """
    h = 0.0
    for p in probs.values():
        if p > 0.0:
            h -= p * math.log2(p)
    return h



def describe_intervals(intervals: Dict[str, Tuple[Fraction, Fraction]]) -> List[str]:
    """Pretty rows for printing cumulative intervals (float view for readability)."""
    rows: List[str] = []
    for sym in ALPHABET:
        lo, hi = intervals[sym]
        rows.append(f"  {sym!r} : [{float(lo):.6f}, {float(hi):.6f})")
    return rows


def load_text_file(path: str) -> str:
    """Read entire text file as UTF-8 string."""
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        return fh.read()


def save_cleaned_text(path: str, text: str) -> None:
    """Persist cleaned corpus for reproducibility."""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


# Coursework rubric aliases (same implementations as above).
build_intervals = build_cumulative_intervals
