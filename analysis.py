"""
Experimental harness: Huffman baseline, block-wise arithmetic coding metrics,
and matplotlib summaries saved under plots/.
"""

from __future__ import annotations

import heapq
import math
import os
import time
import tracemalloc
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

from decoder import arithmetic_decode, verify_block
from encoder import arithmetic_encode
from utils import ALPHABET


@dataclass
class BlockResult:
    text: str
    encoded_value: Fraction
    low: Fraction
    high: Fraction
    width: Fraction
    bits_total: float
    bits_per_symbol: float
    encode_time_s: float


def compute_average_bits(blocks: Sequence[BlockResult], symbols_total: int) -> float:
    """Weighted average bits per symbol across encoded blocks."""
    if symbols_total <= 0:
        return math.nan
    return sum(b.bits_total for b in blocks) / symbols_total


def split_blocks(text: str, block_size: int) -> List[str]:
    """Contiguous partition; last chunk may be shorter."""
    if block_size <= 0:
        raise ValueError("block_size must be positive.")
    return [text[i : i + block_size] for i in range(0, len(text), block_size)]


def _encode_blocks(
    text: str,
    intervals: Dict[str, Tuple[Fraction, Fraction]],
    n: int,
) -> List[BlockResult]:
    blocks = split_blocks(text, n)
    results: List[BlockResult] = []
    for chunk in blocks:
        t0 = time.perf_counter()
        val, low, high, width, bits = arithmetic_encode(chunk, intervals)
        t1 = time.perf_counter()
        bps = bits / len(chunk) if len(chunk) > 0 else math.nan
        results.append(
            BlockResult(
                text=chunk,
                encoded_value=val,
                low=low,
                high=high,
                width=width,
                bits_total=bits,
                bits_per_symbol=bps,
                encode_time_s=t1 - t0,
            )
        )
    return results


def verify_all_blocks(
    blocks: Sequence[BlockResult],
    intervals: Dict[str, Tuple[Fraction, Fraction]],
) -> bool:
    """Return True iff every block round-trips exactly."""
    for b in blocks:
        if not verify_block(b.text, b.encoded_value, intervals):
            return False
        dec = arithmetic_decode(b.encoded_value, intervals, len(b.text))
        if dec != b.text:
            return False
    return True


def _huffman_codes_from_positive_weights(weights: Dict[str, float]) -> Dict[str, str]:
    """Build Huffman prefixes for arbitrary string-valued symbols."""
    heap: List[Tuple[float, int, object]] = []
    counter = 0
    for sym, w in weights.items():
        if w <= 0.0:
            continue
        heapq.heappush(heap, (w, counter, sym))
        counter += 1

    if not heap:
        return {}

    if len(heap) == 1:
        _w, _i, sym = heap[0]
        return {str(sym): "0"}

    while len(heap) > 1:
        p1, _, left = heapq.heappop(heap)
        p2, _, right = heapq.heappop(heap)
        heapq.heappush(heap, (p1 + p2, counter, (left, right)))
        counter += 1

    (_weight, _cid, root) = heap[0]
    codes: Dict[str, str] = {}

    def walk(node: object, prefix: str) -> None:
        if isinstance(node, str):
            codes[node] = prefix if prefix else "0"
            return
        left, right = node  # type: ignore[misc]
        walk(left, prefix + "0")
        walk(right, prefix + "1")

    walk(root, "")
    return codes


def huffman_codes(probs: Dict[str, float]) -> Dict[str, str]:
    """
    Canonical Huffman code strings over the lowercase alphabet weights.

    Builds a binary tree by repeatedly merging the two smallest weights.
    """
    return _huffman_codes_from_positive_weights({s: probs[s] for s in ALPHABET if probs.get(s, 0.0) > 0.0})


# Ignore block-Huffman points when almost every N-letter chunk is unique; length/N would
# falsely look ~0 compared to entropy (few samples ⇒ tiny empirical Huffman alphabet).
MIN_FULL_BLOCKS_FOR_HUFFMAN_CHUNK_STATS = 100


def huffman_block_average_bits_per_symbol(text: str, block_size: int) -> float:
    """
    Huffman code where each contiguous full block of ``block_size`` letters is ONE
    source symbol.

    Returned value is Σ p(chunk)·len(code(chunk)) / block_size — comparable to a
    per-letter rate where one codeword is emitted once per chunk.

    Kraft slack is ~≤1 binary digit **per Huffman-coded super-symbol**, so dividing
    by ``block_size`` typically makes this **decrease toward H(X) as block_size grows**
    under a matched model (courses often summarize this as “length improves with n”).
    """
    if block_size <= 0 or not text:
        return math.nan
    chunks = [c for c in split_blocks(text, block_size) if len(c) == block_size]
    if len(chunks) < MIN_FULL_BLOCKS_FOR_HUFFMAN_CHUNK_STATS:
        return math.nan
    freq: Dict[str, int] = {}
    for c in chunks:
        freq[c] = freq.get(c, 0) + 1
    if len(freq) / float(len(chunks)) >= 0.92:
        # Nearly all chunks distinct ⇒ empirical Huffman alphabet is basically "one codeword
        # per observed string" ⇒ E[L]/N collapses toward log₂(#chunks)/N, not the entropy rate.
        return math.nan
    total_f = sum(freq.values())
    weights = {c: fc / total_f for c, fc in freq.items()}
    codes = _huffman_codes_from_positive_weights(weights)
    exp_bits_per_chunk = sum(weights[c] * len(codes[c]) for c in weights)
    return exp_bits_per_chunk / float(block_size)


def huffman_average_bits_per_symbol(probs: Dict[str, float]) -> float:
    """Kraft-aligned expectation Σ p_i * len(code_i)."""
    codes = huffman_codes(probs)
    exp_len = 0.0
    for sym in ALPHABET:
        p = probs[sym]
        if p <= 0.0:
            continue
        if sym not in codes:
            # Extremely degenerate single-symbol source fallback.
            exp_len += p * 0.0
        else:
            exp_len += p * len(codes[sym])
    return exp_len


def run_experiments(
    text: str,
    intervals: Dict[str, Tuple[Fraction, Fraction]],
    block_sizes: Iterable[int],
) -> Dict[int, dict]:
    """
    Encode/decode every block size, capture timings and widths.

    Returns mapping N → aggregate metrics dict for printing/tabulating.
    """
    stats: Dict[int, dict] = {}
    for n in block_sizes:
        tracemalloc.start()
        t0 = time.perf_counter()

        blocks = _encode_blocks(text, intervals, n)
        ok = verify_all_blocks(blocks, intervals)

        wall = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        symbols = sum(len(b.text) for b in blocks)
        avg_bps = compute_average_bits(blocks, symbols)
        widths = np.array([float(b.width) for b in blocks], dtype=float)
        ratios = []
        for b in blocks:
            if b.bits_total < math.inf and b.bits_total > 0:
                ratios.append((8.0 * len(b.text)) / b.bits_total)
        avg_compression_ratio = float(np.mean(ratios)) if ratios else math.nan
        full_only = [b for b in blocks if len(b.text) == n]
        mean_bits_per_block_all = (
            float(np.mean([b.bits_total for b in blocks])) if blocks else math.nan
        )
        mean_bits_per_block_full = (
            float(np.mean([b.bits_total for b in full_only])) if full_only else math.nan
        )
        huff_block_bps = huffman_block_average_bits_per_symbol(text, n)
        stats[n] = {
            "blocks": blocks,
            "verified": ok,
            "symbols_total": symbols,
            "avg_bits_per_symbol": avg_bps,
            "avg_bits_per_block": mean_bits_per_block_all,
            "avg_bits_per_full_block": mean_bits_per_block_full,
            "huffman_block_avg_bps": huff_block_bps,
            "num_full_blocks": len(full_only),
            "avg_block_encode_time_ms": float(np.mean([b.encode_time_s for b in blocks])) * 1000.0,
            "total_wall_time_ms": wall * 1000.0,
            "peak_memory_bytes": peak,
            "avg_compression_ratio": avg_compression_ratio,
            "mean_interval_width": float(np.mean(widths)),
            "min_interval_width": float(np.min(widths)),
        }
    return stats


def compression_ratio_series(stats_for_n: dict) -> float:
    """Mean ratio uncompressed_ascii_bits / arithmetic_bits across blocks."""
    return float(stats_for_n.get("avg_compression_ratio", math.nan))


def generate_plots(
    entropy_val: float,
    arithmetic_avgs: Dict[int, float],
    bits_per_full_block_by_n: Dict[int, float],
    huffman_block_avgs: Dict[int, float],
    huffman_avg: float,
    compression_by_n: Dict[int, float],
    runtime_by_n: Dict[int, float],
    freq_counts_for_hist: Dict[str, int],
    out_dir: str = "plots",
) -> None:
    """Emit matplotlib figures required by the coursework brief."""
    os.makedirs(out_dir, exist_ok=True)
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        plt.style.use("ggplot")

    ns_sorted = sorted(arithmetic_avgs.keys())

    # 1) Arithmetic (marginal model) ≈ flat in N; block Huffman E[L]/N trends down as N grows (integer slack / N)
    plt.figure(figsize=(9, 5))
    plt.plot(
        ns_sorted,
        [arithmetic_avgs[n] for n in ns_sorted],
        marker="o",
        label="Arithmetic (marginal i.i.d.): corpus avg bits/sym",
    )
    huff_pts = [(n, huffman_block_avgs[n]) for n in ns_sorted if math.isfinite(huffman_block_avgs.get(n, math.nan))]
    if huff_pts:
        n_h, y_h = zip(*huff_pts)
        plt.plot(
            n_h,
            y_h,
            marker="s",
            linestyle="-",
            label="Huffman: one codeword / N-block (E[L]÷N, empirical)",
        )
    huff_ext_bound = [entropy_val + 1.0 / n for n in ns_sorted]
    plt.plot(
        ns_sorted,
        huff_ext_bound,
        linestyle=":",
        color="tab:gray",
        linewidth=1.5,
        label="Loose i.i.d. bound: H(X)+1/N (tuple Huffman excess ÷N)",
    )
    plt.axhline(entropy_val, color="tab:red", linestyle="--", label=f"H(X) = {entropy_val:.4f} bits/sym")
    plt.title("Bits per symbol vs block size N")
    plt.xlabel("Block size N (symbols)")
    plt.ylabel("Average bits per source symbol")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "bits_vs_blocksize.png"), dpi=150)
    plt.close()

    # 2) Mean coded length per block grows ~ proportionally with N (E[L_block]≈N·H for matched i.i.d. model)
    plt.figure(figsize=(9, 5))
    ns_b = sorted(bits_per_full_block_by_n.keys())
    valid_ns = [n for n in ns_b if math.isfinite(bits_per_full_block_by_n.get(n, math.nan))]
    if valid_ns:
        empirical_bits = [bits_per_full_block_by_n[n] for n in valid_ns]
        theory_line = [n * entropy_val for n in valid_ns]
        plt.plot(valid_ns, empirical_bits, marker="o", label="Empirical mean −log₂(width) per block (full blocks)")
        plt.plot(
            valid_ns,
            theory_line,
            linestyle="--",
            color="tab:red",
            label=f"Theory E[L_block] ≈ N·H = N×{entropy_val:.4f}",
        )
        plt.legend(loc="upper left")
    plt.title("Arithmetic coding: average coded length per block vs block size N")
    plt.xlabel("Block size N (symbols)")
    plt.ylabel("Mean bits per block (~ idealized −log₂ interval width)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "expected_bits_per_block_vs_blocksize.png"), dpi=150)
    plt.close()

    # 3) Entropy vs Arithmetic vs Huffman (bar)
    plt.figure(figsize=(7, 4))
    labels = ["Entropy\n(lower bound)", "Huffman\n(integer-length)", "Arithmetic\n(block-weighted avg*)"]
    vals = [entropy_val, huffman_avg, float(np.mean(list(arithmetic_avgs.values())))]
    colors = ["#c0392b", "#27ae60", "#2980b9"]
    plt.bar(labels, vals, color=colors)
    plt.ylabel("Bits per symbol")
    plt.title("Source Entropy vs Practical Codes (*mean across tested N)")
    for i, v in enumerate(vals):
        plt.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "entropy_vs_codes.png"), dpi=150)
    plt.close()

    # 4) Compression ratio vs block size
    plt.figure(figsize=(9, 5))
    plt.plot(sorted(compression_by_n.keys()), [compression_by_n[k] for k in sorted(compression_by_n.keys())], marker="s")
    plt.title("Compression Ratio vs Block Size")
    plt.xlabel("Block size N")
    plt.ylabel("Compression ratio (8-bit ASCII bits / arithmetic bits)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "compression_vs_blocksize.png"), dpi=150)
    plt.close()

    # 5) Runtime vs block size (wall clock for full encode pass)
    plt.figure(figsize=(9, 5))
    plt.plot(sorted(runtime_by_n.keys()), [runtime_by_n[k] for k in sorted(runtime_by_n.keys())], marker="d", color="#8e44ad")
    plt.title("Experiment Wall-Clock Time vs Block Size")
    plt.xlabel("Block size N")
    plt.ylabel("Total encode wall time (ms)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "runtime_vs_blocksize.png"), dpi=150)
    plt.close()

    # 6) Histogram of letter frequencies (advanced visualization)
    plt.figure(figsize=(11, 4))
    letters = list(ALPHABET)
    heights = [freq_counts_for_hist[ch] for ch in letters]
    plt.bar(letters, heights, color="#34495e")
    plt.title("Letter Histogram (cleaned corpus)")
    plt.xlabel("Symbol")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "frequency_histogram.png"), dpi=150)
    plt.close()


def huffman_comparison(probs: Dict[str, float]) -> Dict[str, object]:
    """
    Package Huffman lengths + codewords for tabulated reporting.

    Returns a dict instead of a tuple so coursework write-ups can cite both the
    expectation and the literal prefix-free codebook.
    """
    return {
        "average_bits_per_symbol": huffman_average_bits_per_symbol(probs),
        "codewords": huffman_codes(probs),
    }


def edge_case_self_tests(intervals: Dict[str, Tuple[Fraction, Fraction]]) -> None:
    """Quick sanity checks for repeated letters and singleton blocks."""
    samples = ["aaaa", "zzzzzz", "abcdefghijklmnopqrstuvwxyz", "etaoinshrdlu"]
    for s in samples:
        val, *_rest = arithmetic_encode(s, intervals)
        assert verify_block(s, val, intervals)
