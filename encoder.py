"""
Arithmetic encoder: interval refinement on [0, 1).

This coursework version keeps **exact** rational endpoints via ``Fraction`` so
intervals never prematurely collapse (floating-point underflow) when blocks
grow. This mirrors industrial rescaling/renormalization ideas while staying
stdlib-only and exam-friendly.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Dict, Tuple


def neg_log2_fraction(width: Fraction) -> float:
    """Compute -log2(width) for a positive rational width."""
    if width <= 0:
        return math.inf
    # width = n/d  ⇒  -log2(width) = log2(d) - log2(n)
    return math.log2(width.denominator) - math.log2(width.numerator)


def arithmetic_encode(
    text: str,
    intervals: Dict[str, Tuple[Fraction, Fraction]],
) -> Tuple[Fraction, Fraction, Fraction, Fraction, float]:
    """
    Encode ``text`` using cdf-defined rational cumulative intervals.

    Updates mirror the textbook recursion:

        rng   = high - low
        high  = low + rng * symbol_high
        low   = low + rng * symbol_low

    Returns:
        tag midpoint Fraction inside [low, high)
        final_low, final_high (Fraction)
        width Fraction
        bits_estimate float ≈ -log2(width)
    """
    low, high = Fraction(0, 1), Fraction(1, 1)
    for sym in text:
        if sym not in intervals:
            raise ValueError(f"Symbol {sym!r} not in alphabet/model intervals.")
        sym_low, sym_high = intervals[sym]
        rng = high - low
        high = low + rng * sym_high
        low = low + rng * sym_low

    width = high - low
    encoded_tag = (low + high) / 2
    bits = neg_log2_fraction(width)
    return encoded_tag, low, high, width, bits


def encode_with_trace(
    text: str,
    intervals: Dict[str, Tuple[Fraction, Fraction]],
) -> list[tuple[str, Fraction, Fraction]]:
    """
    Produce step-by-step interval endpoints after each symbol (for demos).

    Each tuple is (symbol, low_after, high_after) using exact rationals.
    """
    trace: list[tuple[str, Fraction, Fraction]] = []
    low, high = Fraction(0, 1), Fraction(1, 1)
    for sym in text:
        sym_low, sym_high = intervals[sym]
        rng = high - low
        high = low + rng * sym_high
        low = low + rng * sym_low
        trace.append((sym, low, high))
    return trace
