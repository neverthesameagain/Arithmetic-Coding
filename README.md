# Arithmetic Coding — Lossless Letter Model

Educational Python project: **encode lowercase English text** using **exact rational-interval arithmetic coding**, decode with a midpoint tag, verify round-trips, compare **idealized lengths** (\(-\log_2\) of final interval width) to **Shannon entropy** and optional **Huffman baselines**. Full theory and formulas live in [`report.md`](report.md).

---

## End-to-end flow

```mermaid
flowchart LR
    subgraph input [Input]
        RAW[input.txt]
    end
    subgraph prep [Preprocess]
        CLN[cleaned_input.txt]
        RAW -->|"preprocess_text: lowercase, a–z only, truncate"| CLN
    end
    subgraph model [Model]
        FR[Counts + Laplace]
        PB[Probabilities]
        CDF[Rational cdf slices on 0 to 1]
        CLN --> FR --> PB --> CDF
    end
    subgraph core [Arithmetic codec]
        ENC["encoder.arithmetic_encode"]
        DEC["decoder.arithmetic_decode"]
        CDF --> ENC
        CDF --> DEC
        ENC -->|"midpoint tag"| DEC
    end
    subgraph exp [Experiments]
        BLK["Split into blocks of length N"]
        STA[Metrics + Huffman compares]
        PLT["plots/*.png"]
        ENC --> BLK --> STA --> PLT
    end
```

1. **`main.py`** loads **`input.txt`**, cleans it with **`utils.preprocess_text`** (letters only, optional length cap), and saves **`cleaned_input.txt`** so runs are reproducible.

2. **`utils`** builds the source model:
   - letter counts with **Laplace +1** smoothing,
   - probabilities,
   - **`Fraction`-exact** cumulative intervals \([\mathrm{low},\mathrm{high})\) partitioning `[0, 1)` per letter.

3. **`encoder.arithmetic_encode`** walks each symbol: affine narrowing into that letter’s slice (`fractions.Fraction` throughout); outputs midpoint tag, final `[low, high)`, width \(w\), and **idealized bits** \(\approx -\log_2 w\) (**`encoder.neg_log2_fraction`**).

4. **`decoder.arithmetic_decode`** takes `(tag, intervals, length)`, repeats cdf lookups mapped back through the interval until **\(N\) symbols**, must match the original stream.

5. **`analysis.run_experiments`** varies block size **`N`**, aggregates **avg bits/symbol**, **avg bits per full block**, optional **Huffman-on-blocks** metrics (when statistics are stable), timings, verification flags.

6. **`analysis.generate_plots`** writes PNGs under **`plots/`** (`bits_vs_blocksize.png`, `expected_bits_per_block_vs_blocksize.png`, entropy comparison bar chart, compression ratio, runtime, histogram).

**Theory note:** Arithmetic coding here uses the **marginal letter model every step**. Corpus-average bits/symbol is therefore **almost flat vs \(N\)** (blocking does not magically lower entropy rate). Separately, **integer Huffman coding of \(N\)-letter supersymbols** has expected length per letter bounded by **`H(X)+1/N`** (decreases as **`N`** grows). The report and plots spell out both—see [`report.md`](report.md).

---

## Project layout

| Path | Role |
| --- | --- |
| `main.py` | CLI: preprocess → model → demo trace → verify → experiments → plots |
| `utils.py` | Text cleaning, counts, probabilities, rational cdf, entropy |
| `encoder.py` | Interval refine, tag, \(-\log_2\) width |
| `decoder.py` | Invert refinement, `verify_block` helpers |
| `analysis.py` | Huffman utilities, block experiments, matplotlib figures |
| `report.md` | Write-up: algorithm, expected length vs \(N\), references |
| `input.txt` | Default raw corpus (swap for your own `.txt`) |
| `cleaned_input.txt` | Generated slice used for stats (overwritten each run) |
| `plots/` | Generated figures (overwritten when plotting is on) |

---

## Setup

```bash
cd Arithmetic-Coding
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Requirements: **Python 3** with **numpy** and **matplotlib** (`requirements.txt`).

---

## Usage

```bash
python main.py                    # default: --length 3000, write plots
python main.py --length 10000 --no-plots
python main.py --demo-string hello --no-plots
python main.py --input /path/to/other.txt --block-sizes 1 2 4 8
```

Common flags:

| Flag | Meaning |
| --- | --- |
| `--input PATH` | Raw text file (UTF-8) |
| `--length N` | Keep first **N** cleaned letters for experiments |
| `--block-sizes …` | Block lengths for independent arithmetic passes |
| `--plots-dir DIR` | Output directory for PNGs |
| `--no-plots` | Skip matplotlib (no `plots/` writes) |
| `--demo-string STR` | Printable step-by-step refine trace |
| `--skip-random-checks` | Omit random chunk encode/decode torture test |

---

## What you get each run

- **Console:** symbol probabilities, cdf table, first-block examples per **\(N\)**, step trace for `--demo-string`, verification banners, tables (bits/symbol, mean bits per block vs **\(N\cdot H\)**, optional Huffman-block column when reliable).
- **`cleaned_input.txt`** — filtered training slice.
- **`plots/*.png`** — unless `--no-plots`.

---

## Quick sanity checks

- Random contiguous blocks and fixed edge cases are exercised from **`main.py`** / **`analysis.edge_case_self_tests`**.
- If something fails, messages point to decode vs interval mismatch (rational paths are exact; float display is for humans only).

---

## Further reading

- [`report.md`](report.md) — algorithm steps, entropy vs idealized length, block size **\(N\)**, limitations, viva-style Q&A.

---

## License / course use

Course / educational use; adapt `input.txt`, lengths, and plots to your assignment brief.
