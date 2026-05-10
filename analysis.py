"""
Block-wise arithmetic coding experiments and plot generation.
"""

from __future__ import annotations

import math
import os
from fractions import Fraction
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from decoder import arithmetic_decode
from encoder import arithmetic_encode
from utils import ALPHABET


def _split_blocks(text: str, n: int) -> List[str]:
    return [text[i: i + n] for i in range(0, len(text), n)]


def run_block_experiments(
    text: str,
    intervals: Dict[str, Tuple[Fraction, Fraction]],
    block_sizes: List[int],
) -> Dict[int, dict]:
    """
    For each block size N:
      - Split text into blocks of N characters.
      - Arithmetic-encode each block.
      - Decode each block and verify it matches the original.
      - Record average bits/symbol.
    """
    results = {}
    for n in block_sizes:
        blocks = _split_blocks(text, n)
        total_bits = 0.0
        total_symbols = 0
        all_ok = True

        for block in blocks:
            tag, low, high, width, bits = arithmetic_encode(block, intervals)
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


def generate_plots(
    stats: Dict[int, dict],
    entropy: float,
    freq: Dict[str, int],
    out_dir: str = "plots",
) -> None:
    """Generate three plots required by the assignment."""
    os.makedirs(out_dir, exist_ok=True)

    # Use a clean style
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.dpi": 150,
    })

    ns = sorted(stats.keys())
    bps = [stats[n]["avg_bits_per_symbol"] for n in ns]

    # ── Plot 1: Bits/symbol vs N ──────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ns, bps, marker="o", color="#2563EB", linewidth=2, markersize=7,
            label="Arithmetic coding (bits/symbol)")
    ax.axhline(entropy, color="#DC2626", linestyle="--", linewidth=1.5,
               label=f"Shannon entropy H(X) = {entropy:.4f} bits/sym")
    ax.set_xlabel("Block size N (symbols)", fontsize=12)
    ax.set_ylabel("Average bits per symbol", fontsize=12)
    ax.set_title("Expected Code Length vs Block Size N", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "bits_vs_blocksize.png"))
    plt.close(fig)

    # ── Plot 2: Compression ratio vs N ───────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    ratios = [(8.0 * stats[n]["total_symbols"]) / stats[n]["total_bits"]
              for n in ns if stats[n]["total_bits"] > 0]
    ax.plot(ns, ratios, marker="s", color="#16A34A", linewidth=2, markersize=7)
    ax.set_xlabel("Block size N (symbols)", fontsize=12)
    ax.set_ylabel("Compression ratio  (8-bit ASCII / arithmetic bits)", fontsize=12)
    ax.set_title("Compression Ratio vs Block Size N", fontsize=14, fontweight="bold")
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "compression_vs_blocksize.png"))
    plt.close(fig)

    # ── Plot 3: Letter frequency histogram ───────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 4))
    letters = list(ALPHABET)
    counts = [freq.get(ch, 0) for ch in letters]
    bars = ax.bar(letters, counts, color="#7C3AED", alpha=0.85)
    ax.set_xlabel("Letter", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("Letter Frequency Histogram (corpus)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "frequency_histogram.png"))
    plt.close(fig)
