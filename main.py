#!/usr/bin/env python3
"""
Driver script for the arithmetic coding coursework pipeline.

Workflow:
1. Load ``input.txt``
2. Clean / truncate corpus → ``cleaned_input.txt``
3. Estimate probabilities + cumulative intervals (cdf for arithmetic coding)
4. Step-by-step arithmetic trace (default ``abc``)
5. Block experiments: idealized length vs N, bits/symbol vs H(X)
6. Plots + optional Huffman baseline for context
7. Verification banners and summary tables
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from fractions import Fraction
from pathlib import Path
from typing import Dict, Tuple

from analysis import edge_case_self_tests, generate_plots, huffman_average_bits_per_symbol, run_experiments
from decoder import arithmetic_decode, verify_block
from encoder import arithmetic_encode, encode_with_trace
from utils import (
    ALPHABET,
    build_cumulative_intervals,
    compute_entropy,
    compute_frequencies,
    compute_probabilities,
    describe_intervals,
    load_text_file,
    preprocess_text,
    raw_letter_counts,
    save_cleaned_text,
)


def print_section(title: str) -> None:
    bar = "=" * len(title)
    print(f"\n{bar}\n{title}\n{bar}")


def format_float_table(headers: list[str], rows: list[list[str]], col_width: int = 14) -> None:
    """Pretty terminal table without external dependencies."""
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    widths = [max(w, col_width) for w in widths]

    def fmt_row(cells: list[str]) -> str:
        return " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(cells))

    print(fmt_row(headers))
    print("-+-".join("-" * w for w in widths))
    for r in rows:
        print(fmt_row(r))


def preprocess_pipeline(raw_text: str, max_chars: int, cleaned_path: Path) -> str:
    cleaned = preprocess_text(raw_text, max_chars=max_chars)
    save_cleaned_text(str(cleaned_path), cleaned)
    return cleaned


def build_model(
    cleaned_text: str,
) -> tuple[Dict[str, int], Dict[str, float], Dict[str, Tuple[Fraction, Fraction]]]:
    freq = compute_frequencies(cleaned_text, laplace=1)
    probs = compute_probabilities(freq)
    intervals = build_cumulative_intervals(freq)
    return freq, probs, intervals


def demonstrate_encoding(trace_word: str, intervals: Dict[str, Tuple[Fraction, Fraction]]) -> None:
    print_section(f"Step-by-step arithmetic coding demo — text = {trace_word!r}")
    print("Interval updates use half-open nesting consistent with the cdf slices.\n")
    low, high = Fraction(0, 1), Fraction(1, 1)
    print(f"Initial interval: low={float(low):.8f}, high={float(high):.8f}")
    step = 1
    for sym, new_low, new_high in encode_with_trace(trace_word, intervals):
        rng = high - low
        sym_low, sym_high = intervals[sym]
        print(f"\nStep {step} — symbol {sym!r}")
        print(f"  Model slice for {sym!r}: [{float(sym_low):.8f}, {float(sym_high):.8f})")
        print(f"  range = high - low = {float(rng):.12f}")
        print(f"  new_low  = low + range * sym_low = {float(new_low):.12f}")
        print(f"  new_high = low + range * sym_high = {float(new_high):.12f}")
        low, high = new_low, new_high
        step += 1
    tag = (low + high) / 2
    width = high - low
    print(f"\nFinal interval: [{float(low):.16f}, {float(high):.16f})")
    print(f"Representative tag (midpoint): {float(tag):.16f}")
    print(f"Interval width (exact rational): {width}")
    decoded = arithmetic_decode(tag, intervals, len(trace_word))
    print(f"Decoded string: {decoded!r}")
    print(f"Matches original? {decoded == trace_word}")


def verify_random_blocks(text: str, intervals: Dict[str, Tuple[Fraction, Fraction]], trials: int = 25, seed: int = 0) -> bool:
    rng = random.Random(seed)
    ok = True
    print_section("Random block verification")
    for _ in range(trials):
        n = rng.randint(1, min(80, len(text)))
        start = rng.randint(0, max(0, len(text) - n))
        chunk = text[start : start + n]
        val, *_rest = arithmetic_encode(chunk, intervals)
        if not verify_block(chunk, val, intervals):
            print(f"FAILED on block {chunk!r}")
            ok = False
            break
    if ok:
        print(f"All {trials} random contiguous blocks decoded successfully.")
        print("Decoding Successful")
    return ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Arithmetic coding demo & experiments.")
    parser.add_argument("--input", type=Path, default=Path("input.txt"), help="Path to raw ASCII/UTF-8 text.")
    parser.add_argument(
        "--length",
        type=int,
        default=3000,
        help="Keep this many cleaned characters for experiments (500–100000 typical).",
    )
    parser.add_argument(
        "--block-sizes",
        type=int,
        nargs="+",
        default=[1, 2, 5, 10, 20, 50],
        help="Block sizes N for independent arithmetic coding passes.",
    )
    parser.add_argument("--plots-dir", type=Path, default=Path("plots"))
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--demo-string", type=str, default="abc")
    parser.add_argument("--skip-random-checks", action="store_true")
    args = parser.parse_args(argv)

    if args.length < 50:
        print("--length must be >= 50 for meaningful statistics.", file=sys.stderr)
        return 1

    root = Path(__file__).resolve().parent
    input_path = args.input if args.input.is_absolute() else root / args.input
    cleaned_path = root / "cleaned_input.txt"

    try:
        raw = load_text_file(str(input_path))
    except OSError as exc:
        print(f"Could not read {input_path}: {exc}", file=sys.stderr)
        return 1

    print_section("Dataset preprocessing")
    cleaned = preprocess_pipeline(raw, args.length, cleaned_path)
    print(f"Loaded raw characters : {len(raw)}")
    print(f"Cleaned characters    : {len(cleaned)} (saved to {cleaned_path})")
    if len(cleaned) < 500:
        print("WARNING: Corpus is very short after cleaning; statistics will be noisy.")

    freq, probs, intervals = build_model(cleaned)
    entropy_val = compute_entropy(probs)
    huff_avg = huffman_average_bits_per_symbol(probs)

    print_section("Symbol probabilities (Laplace-smoothed)")
    rows = [[sym, f"{probs[sym]:.6f}"] for sym in ALPHABET]
    format_float_table(["Symbol", "P(symbol)"], rows, col_width=10)

    print_section("Cumulative intervals [low, high)")
    print("\n".join(describe_intervals(intervals)))

    print_section("Example encoded values (first blocks per block size)")
    example_rows = []
    for n in args.block_sizes:
        chunk = cleaned[:n]
        val, low, high, width, bits = arithmetic_encode(chunk, intervals)
        ok = verify_block(chunk, val, intervals)
        example_rows.append(
            [
                str(n),
                repr(chunk[:40] + ("..." if len(chunk) > 40 else "")),
                f"{float(val):.14f}",
                f"{float(width):.3e}",
                f"{bits/(len(chunk) if chunk else 1):.5f}",
                "yes" if ok else "NO",
            ]
        )
    format_float_table(["N", "Prefix", "encoded_value", "width", "bits/sym", "ok?"], example_rows, col_width=16)

    demonstrate_encoding(args.demo_string, intervals)

    print_section("Automated edge-case battery")
    try:
        edge_case_self_tests(intervals)
        print("Edge-case sequences passed internal asserts.")
    except AssertionError as exc:
        print(f"Edge-case failure: {exc}", file=sys.stderr)
        return 2

    if not args.skip_random_checks:
        if not verify_random_blocks(cleaned, intervals):
            return 3

    print_section("Block experiments — compression statistics")
    stats = run_experiments(cleaned, intervals, args.block_sizes)
    exp_rows = []
    arithmetic_avgs: Dict[int, float] = {}
    bits_per_full_block_by_n: Dict[int, float] = {}
    huffman_block_by_n: Dict[int, float] = {}
    compression_by_n: Dict[int, float] = {}
    runtime_by_n: Dict[int, float] = {}
    all_verified = True
    for n in sorted(stats.keys()):
        s = stats[n]
        all_verified &= bool(s["verified"])
        arithmetic_avgs[n] = float(s["avg_bits_per_symbol"])
        bits_per_full_block_by_n[n] = float(s["avg_bits_per_full_block"])
        huffman_block_by_n[n] = float(s["huffman_block_avg_bps"])
        compression_by_n[n] = float(s["avg_compression_ratio"])
        runtime_by_n[n] = float(s["total_wall_time_ms"])
        h_times_n = n * entropy_val
        mean_fb = float(s["avg_bits_per_full_block"])
        huff_b = float(s["huffman_block_avg_bps"])
        exp_rows.append(
            [
                str(n),
                f"{s['avg_bits_per_symbol']:.5f}",
                f"{huff_b:.5f}" if math.isfinite(huff_b) else "n/a",
                f"{mean_fb:.4f}" if math.isfinite(mean_fb) else "n/a",
                f"{h_times_n:.4f}",
                f"{s['avg_compression_ratio']:.4f}",
                f"{s['total_wall_time_ms']:.3f}",
                f"{s['peak_memory_bytes']/1024:.2f}",
                "yes" if s["verified"] else "NO",
            ]
        )
    format_float_table(
        ["N", "arith b/sym", "Huffblk b/sym", "mean L (full)", "N·H", "compr.", "wall ms", "peak KiB", "ok?"],
        exp_rows,
        col_width=12,
    )

    print_section("Entropy vs coders (brief Huffman baseline)")
    compare_rows = [
        ["Entropy H(X)", f"{entropy_val:.6f}"],
        ["Huffman E[L]", f"{huff_avg:.6f}"],
        ["Arithmetic (mean over N)", f"{sum(arithmetic_avgs.values())/len(arithmetic_avgs):.6f}"],
    ]
    format_float_table(["Quantity", "bits/symbol"], compare_rows)
    print("\nBlock Huffman (Huffblk): one binary codeword per disjoint N-letter chunk;")
    print("E[codeword length]/N typically decreases as N grows (up to ~1 bit slack per chunk, divided by N).")
    print("Arithmetic refines with the same marginal letter probabilities each step, so")
    print("corpus-average bits/symbol ~ cross-entropy and stays nearly flat in N.")

    print_section("Verification summary")
    if all_verified:
        print("Global block-wise decoding matched originals for every tested N.")
        print("Decoding Successful")
    else:
        print("Some blocks failed verification — inspect floating-point precision.")
        return 4

    if not args.no_plots:
        hist_counts = raw_letter_counts(cleaned)
        generate_plots(
            entropy_val=entropy_val,
            arithmetic_avgs=arithmetic_avgs,
            bits_per_full_block_by_n=bits_per_full_block_by_n,
            huffman_block_avgs=huffman_block_by_n,
            huffman_avg=huff_avg,
            compression_by_n=compression_by_n,
            runtime_by_n=runtime_by_n,
            freq_counts_for_hist=hist_counts,
            out_dir=str(args.plots_dir if args.plots_dir.is_absolute() else root / args.plots_dir),
        )
        print_section("Plots written")
        print(f"Figures saved under: {args.plots_dir}")

    print_section("Done")
    print("Consult report.md for theory, derivations, precision discussion, and viva Q&A.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
