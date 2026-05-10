"""
Block-wise arithmetic coding experiments and plot generation.
"""

from __future__ import annotations

import math
import os
from fractions import Fraction
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from decoder import arithmetic_decode
from encoder import arithmetic_encode
from utils import ALPHABET


# ── helpers ──────────────────────────────────────────────────────────────────

def _split_blocks(text: str, n: int) -> List[str]:
    return [text[i: i + n] for i in range(0, len(text), n)]


def _fraction_bits(width: Fraction) -> float:
    """Compute -log2(width) from an exact Fraction without float cancellation."""
    if width <= 0:
        return math.inf
    # -log2(n/d) = log2(d) - log2(n)
    return math.log2(width.denominator) - math.log2(width.numerator)


# ── experiment ────────────────────────────────────────────────────────────────

def run_block_experiments(
    text: str,
    intervals: Dict[str, Tuple[Fraction, Fraction]],
    block_sizes: List[int],
) -> Dict[int, dict]:
    """
    For each block size N:
      - Split text into non-overlapping blocks of N characters.
      - Arithmetic-encode each block → compute bits = -log2(interval width).
      - Decode and verify the block matches the original.
      - Record average bits/symbol.
    """
    results = {}
    for n in block_sizes:
        blocks = _split_blocks(text, n)
        total_bits = 0.0
        total_symbols = 0
        all_ok = True

        for block in blocks:
            tag, low, high, width, _ = arithmetic_encode(block, intervals)
            bits = _fraction_bits(width)      # precise, no float cancellation
            decoded = arithmetic_decode(tag, intervals, len(block))
            if decoded != block:
                all_ok = False
            total_bits += bits
            total_symbols += len(block)

        avg_bps = total_bits / total_symbols if total_symbols > 0 else math.nan
        results[n] = {
            "avg_bits_per_symbol": avg_bps,
            "total_bits": total_bits,
            "total_symbols": total_symbols,
            "num_blocks": len(blocks),
            "all_decoded_ok": all_ok,
        }
    return results


# ── plots ─────────────────────────────────────────────────────────────────────

def _style():
    """Apply a clean, presentation-ready style."""
    plt.rcParams.update({
        "font.family":        "DejaVu Sans",
        "font.size":          11,
        "axes.titlesize":     13,
        "axes.titleweight":   "bold",
        "axes.labelsize":     11,
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "axes.grid":          True,
        "grid.color":         "#cccccc",
        "grid.linestyle":     "--",
        "grid.alpha":         0.5,
        "figure.dpi":         150,
        "legend.framealpha":  0.9,
        "legend.fontsize":    9,
    })


def generate_plots(
    stats: Dict[int, dict],
    entropy: float,
    freq: Dict[str, int],
    out_dir: str = "plots",
) -> None:
    """
    Save three plots that illustrate the key results of the assignment:

      Plot 1 — bits/block vs N   (linear growth, matches N·H(X))
      Plot 2 — bits/symbol vs N  (arithmetic coding flat at H(X);
                                   Huffman upper bound H(X)+1/N converges)
      Plot 3 — letter frequency histogram
    """
    os.makedirs(out_dir, exist_ok=True)
    _style()

    ns  = sorted(stats.keys())
    bps = [round(stats[n]["avg_bits_per_symbol"], 8) for n in ns]
    bpb = [round(stats[n]["total_bits"] / stats[n]["num_blocks"], 6) for n in ns]

    # ── Plot 1: bits/block vs N ──────────────────────────────────────────────
    # Expected bits per block = N × H(X).  This grows linearly with N.
    theory = [n * entropy for n in ns]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ns, bpb, marker="o", color="#2563EB", linewidth=2.5,
            markersize=8, label="Arithmetic coding  −log₂(width) / block")
    ax.plot(ns, theory, linestyle="--", color="#DC2626", linewidth=1.8,
            label=f"Theory  N × H(X)  [H(X) = {entropy:.4f} bits/sym]")
    ax.set_xlabel("Block size N (symbols)")
    ax.set_ylabel("Average bits per block")
    ax.set_title("Expected Code Length per Block vs Block Size N")
    ax.legend()
    ax.set_xticks(ns)
    # Force clean integer y-axis labels
    ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "bits_per_block_vs_N.png"))
    plt.close(fig)

    # ── Plot 2: bits/symbol vs N ─────────────────────────────────────────────
    # Arithmetic coding stays flat at H(X) (ideal).
    # Huffman coding (integer lengths) has up to 1 extra bit per block →
    #   per-symbol overhead = 1/N → 0 as N grows.
    huffman_bound = [entropy + 1.0 / n for n in ns]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ns, [entropy] * len(ns), linestyle="--", color="#DC2626",
            linewidth=2, label=f"Shannon entropy  H(X) = {entropy:.4f} bits/sym")
    ax.plot(ns, huffman_bound, marker="s", color="#F59E0B", linewidth=2,
            markersize=8, linestyle="-",
            label="Huffman upper bound  H(X) + 1/N  (improves with N)")
    ax.plot(ns, bps, marker="o", color="#2563EB", linewidth=2.5,
            markersize=8, label="Arithmetic coding  (achieves H(X) exactly)")
    ax.set_xlabel("Block size N (symbols)")
    ax.set_ylabel("Average bits per symbol")
    ax.set_title("Bits per Symbol vs Block Size N\n(Why expected length improves as N increases)")
    ax.legend()
    ax.set_xticks(ns)
    # Tight y range so differences are visible
    y_lo = entropy - 0.15
    y_hi = max(huffman_bound) + 0.15
    ax.set_ylim(y_lo, y_hi)
    ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.3f"))
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "bits_per_symbol_vs_N.png"))
    plt.close(fig)

    # ── Plot 3: Letter frequency histogram ───────────────────────────────────
    letters = [ch for ch in ALPHABET if freq.get(ch, 0) > 0]
    counts  = [freq[ch] for ch in letters]

    fig, ax = plt.subplots(figsize=(12, 4))
    bars = ax.bar(letters, counts, color="#7C3AED", alpha=0.85, edgecolor="white")
    ax.set_xlabel("Letter")
    ax.set_ylabel("Count")
    ax.set_title("Letter Frequency Histogram  (cleaned corpus, 1000 chars)")
    # Annotate top 5 bars
    top5 = sorted(zip(counts, letters), reverse=True)[:5]
    top5_letters = {ch for _, ch in top5}
    for bar, ch in zip(bars, letters):
        if ch in top5_letters:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.5,
                    str(int(bar.get_height())),
                    ha="center", va="bottom", fontsize=8, color="#7C3AED")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "frequency_histogram.png"))
    plt.close(fig)
