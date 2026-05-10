#!/usr/bin/env python3
"""
Arithmetic Coding — main driver script.

Assignment tasks:
  1. Load a text file (~1000+ characters, lowercase letters only).
  2. Compute probability of each of the 26 letters.
  3. Build cumulative intervals for arithmetic coding.
  4. Encode blocks of N characters and record the tag (codeword).
  5. Decode each tag back to the original block and verify correctness.
  6. Show that expected code length (bits/symbol) decreases as N increases.
  7. Save plots under plots/.

Usage:
    python main.py
    python main.py --input input.txt --block-sizes 1 5 10 20 --length 1000
"""

import argparse
import math
from fractions import Fraction
from pathlib import Path

from analysis import run_block_experiments, generate_plots
from decoder import arithmetic_decode
from encoder import arithmetic_encode, encode_with_trace
from utils import (
    ALPHABET,
    preprocess_text,
    compute_frequencies,
    compute_probabilities,
    build_cumulative_intervals,
    compute_entropy,
    describe_intervals,
    load_text_file,
    save_cleaned_text,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def section(title: str) -> None:
    bar = "=" * len(title)
    print(f"\n{bar}\n{title}\n{bar}")


def print_table(headers: list, rows: list, col_width: int = 14) -> None:
    widths = [max(len(h), *(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]
    widths = [max(w, col_width) for w in widths]
    sep = "-+-".join("-" * w for w in widths)
    fmt = " | ".join("{:<{}}".format(h, widths[i]) for i, h in enumerate(headers))
    print(fmt)
    print(sep)
    for row in rows:
        print(" | ".join("{:<{}}".format(str(row[i]), widths[i]) for i in range(len(headers))))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Arithmetic Coding Demo")
    parser.add_argument("--input", type=Path, default=Path("input.txt"))
    parser.add_argument("--length", type=int, default=1000,
                        help="Number of cleaned characters to use (default: 1000)")
    parser.add_argument("--block-sizes", type=int, nargs="+", default=[1, 5, 10, 20],
                        help="Block sizes N to evaluate (default: 1 5 10 20)")
    parser.add_argument("--demo", type=str, default="hello",
                        help="Short word to show step-by-step encoding trace")
    parser.add_argument("--plots-dir", type=Path, default=Path("plots"))
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    input_path = args.input if args.input.is_absolute() else root / args.input

    # ------------------------------------------------------------------ #
    # Step 1 — Load and preprocess text
    # ------------------------------------------------------------------ #
    section("Step 1 — Load & preprocess text")
    raw = load_text_file(str(input_path))
    text = preprocess_text(raw, max_chars=args.length)
    save_cleaned_text(str(root / "cleaned_input.txt"), text)
    print(f"  Raw characters        : {len(raw)}")
    print(f"  Cleaned characters    : {len(text)}  (a–z only, saved to cleaned_input.txt)")

    # ------------------------------------------------------------------ #
    # Step 2 — Probability of each letter
    # ------------------------------------------------------------------ #
    section("Step 2 — Letter probabilities")
    freq = compute_frequencies(text)          # raw counts (no smoothing)
    probs = compute_probabilities(freq)
    entropy = compute_entropy(probs)

    rows = [[sym, str(freq[sym]), f"{probs[sym]:.6f}"] for sym in ALPHABET]
    print_table(["Letter", "Count", "Probability"], rows, col_width=12)
    print(f"\n  Shannon entropy H(X) = {entropy:.6f} bits/symbol")

    # ------------------------------------------------------------------ #
    # Step 3 — Cumulative intervals
    # ------------------------------------------------------------------ #
    section("Step 3 — Cumulative intervals [low, high)")
    intervals = build_cumulative_intervals(freq)
    for line in describe_intervals(intervals):
        print(line)

    # ------------------------------------------------------------------ #
    # Step 4 — Step-by-step encoding trace (demo word)
    # ------------------------------------------------------------------ #
    demo_word = args.demo.lower()
    demo_word = "".join(ch for ch in demo_word if ch in ALPHABET) or "hello"
    section(f"Step 4 — Step-by-step encoding trace for '{demo_word}'")

    low, high = Fraction(0), Fraction(1)
    print(f"  Start : [{float(low):.8f}, {float(high):.8f})")
    for sym, new_low, new_high in encode_with_trace(demo_word, intervals):
        print(f"  '{sym}'  : [{float(new_low):.8f}, {float(new_high):.8f})")
        low, high = new_low, new_high

    tag = (low + high) / 2
    width = high - low
    bits = -math.log2(float(width))
    print(f"\n  Final interval width : {float(width):.4e}")
    print(f"  Tag (midpoint)       : {float(tag):.10f}")
    print(f"  Bits needed          : {bits:.4f}")

    # Decode
    decoded = arithmetic_decode(tag, intervals, len(demo_word))
    print(f"  Decoded              : '{decoded}'")
    print(f"  Matches original?    : {decoded == demo_word}")

    # ------------------------------------------------------------------ #
    # Step 5 — Block experiments: expected length vs N
    # ------------------------------------------------------------------ #
    section("Step 5 — Expected code length vs block size N")
    stats = run_block_experiments(text, intervals, args.block_sizes)

    exp_rows = []
    for n in sorted(stats):
        s = stats[n]
        exp_blocks = n * entropy                   # theoretical: N × H(X)
        avg_block  = s['total_bits'] / s['num_blocks']  # empirical mean bits/block
        exp_rows.append([
            str(n),
            str(s['num_blocks']),
            f"{avg_block:.4f}",
            f"{exp_blocks:.4f}",
            f"{s['avg_bits_per_symbol']:.6f}",
            f"{entropy:.6f}",
            "YES" if s["all_decoded_ok"] else "FAIL",
        ])
    print_table(
        ["N", "#blocks", "bits/block", "N·H(X)", "bits/sym", "H(X)", "decoded OK?"],
        exp_rows,
        col_width=11,
    )
    print()
    print("  Key insight:")
    print("  Arithmetic coding emits exactly -log2(interval_width) bits per block.")
    print("  With exact Fraction arithmetic this equals the cross-entropy N·H(X) for")
    print("  an i.i.d. source — so bits/symbol stays flat at H(X) for all N.")
    print()
    print("  In practice (integer-length codes like Huffman), there is up to 1 bit")
    print("  of rounding overhead PER BLOCK.  Dividing by N makes it → 0 as N grows,")
    print("  which is why 'expected length improves when N increases' for Huffman.")
    print("  Arithmetic coding already achieves this limit — it is the benchmark.")

    # Verify every block decoded correctly
    section("Step 6 — Decoding verification")
    all_ok = all(stats[n]["all_decoded_ok"] for n in stats)
    if all_ok:
        print("  All blocks decoded successfully for every tested N. ✓")
    else:
        for n in stats:
            if not stats[n]["all_decoded_ok"]:
                print(f"  FAILED for N={n}")

    # ------------------------------------------------------------------ #
    # Step 7 — Plots
    # ------------------------------------------------------------------ #
    section("Step 7 — Generating plots")
    plots_dir = args.plots_dir if args.plots_dir.is_absolute() else root / args.plots_dir
    generate_plots(stats, entropy, freq, str(plots_dir))
    print(f"  Plots saved to: {plots_dir}/")
    print("    bits_per_block_vs_N.png")
    print("    bits_per_symbol_vs_N.png")
    print("    frequency_histogram.png")

    section("Done")


if __name__ == "__main__":
    main()
