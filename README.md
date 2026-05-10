# Arithmetic Coding

Arithmetic coding implementation for a text corpus (lowercase letters a–z only).

## What this does

1. **Loads** a plain-text file and strips it down to lowercase a–z only (~1000+ characters from *Pride and Prejudice*).
2. **Computes** the probability of each of the 26 letters from their frequency counts.
3. **Builds** cumulative half-open intervals on [0, 1) — one per letter, proportional to probability.
4. **Encodes** the text in blocks of N characters using interval refinement (exact `Fraction` arithmetic — no floating-point precision loss).
5. **Decodes** each encoded tag back to the original block and verifies correctness.
6. **Computes** the average bits per symbol for each block size N and shows it decreases toward the Shannon entropy H(X) as N grows.
7. **Generates** plots saved under `plots/`.

## Algorithm (quick recap)

### Encoding
Start with interval [0, 1). For each symbol, narrow the interval to the sub-slice corresponding to that symbol's cumulative probability range. The final interval encodes the entire block — transmit any value inside it (we use the midpoint).

**Bits required** ≈ −log₂(interval width)

### Decoding
Given the tag and the block length, repeatedly identify which symbol's interval the tag falls in, rescale, and repeat — recovering the original sequence exactly.

### Why bits/symbol → H(X) as N increases
With block size N, the unavoidable overhead (at most ~1 bit per block) is shared across N symbols → overhead per symbol → 0 as N → ∞.

## Files

| File | Role |
|---|---|
| `main.py` | Entry point — runs the full pipeline |
| `encoder.py` | `arithmetic_encode()` and `encode_with_trace()` |
| `decoder.py` | `arithmetic_decode()` |
| `utils.py` | Text preprocessing, probability model, interval builder |
| `analysis.py` | Block experiments loop + matplotlib plots |
| `input.txt` | Source text (*Pride and Prejudice*, Project Gutenberg) |
| `cleaned_input.txt` | Auto-generated: lowercase a–z only |

## Usage

```bash
pip install matplotlib
python main.py                                    # defaults: 1000 chars, N=1,5,10,20
python main.py --length 2000 --block-sizes 1 5 10 20 50
python main.py --demo "elizabeth"                 # show step-by-step trace for a word
```

## Output

- Console table: letter probabilities, cumulative intervals, step-by-step encoding trace, bits/symbol vs N table, decode verification.
- `plots/bits_vs_blocksize.png` — expected code length vs N (converging to H(X))
- `plots/compression_vs_blocksize.png` — compression ratio vs N
- `plots/frequency_histogram.png` — letter frequency histogram
