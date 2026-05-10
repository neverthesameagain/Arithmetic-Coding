"""
Arithmetic decoder: invert rational interval refinement.

The decoder mirrors the encoder line-by-line but selects symbols by comparing
the scaled tag against cumulative cdf slices in exact ``Fraction`` arithmetic.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Dict, Tuple

from utils import ALPHABET


def _lookup_symbol_scaled(scaled: Fraction, intervals: Dict[str, Tuple[Fraction, Fraction]]) -> str:
    """Return the unique letter whose half-open cdf slice contains ``scaled``."""
    for sym in ALPHABET:
        lo, hi = intervals[sym]
        if scaled >= lo and scaled < hi:
            return sym
    raise ValueError(f"Scaled tag {scaled} lies outside the model cdf.")


def arithmetic_decode(
    tag: Fraction,
    intervals: Dict[str, Tuple[Fraction, Fraction]],
    length: int,
) -> str:
    """Decode ``length`` symbols using the shared cdf model."""
    if length <= 0:
        return ""

    low, high = Fraction(0, 1), Fraction(1, 1)
    out: list[str] = []
    for _ in range(length):
        rng = high - low
        scaled = (tag - low) / rng
        sym = _lookup_symbol_scaled(scaled, intervals)
        sym_low, sym_high = intervals[sym]
        high = low + rng * sym_high
        low = low + rng * sym_low
        out.append(sym)
    return "".join(out)


def verify_block(text: str, tag: Fraction, intervals: Dict[str, Tuple[Fraction, Fraction]]) -> bool:
    """Decode ``len(text)`` symbols and compare to ``text``."""
    decoded = arithmetic_decode(tag, intervals, len(text))
    return decoded == text
