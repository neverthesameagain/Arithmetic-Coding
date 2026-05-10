# Arithmetic Coding: Mechanism, Idealized Length, and Dependence on Block Size

**Author:** Course project — Information Theory & Data Compression  
**Codebase:** `main.py`, `encoder.py`, `decoder.py`, `utils.py`, `analysis.py`

---

## Abstract

This project explains **how arithmetic coding works** on a fixed probability model: nested half-open subintervals of \([0,1)\), one fractional tag inside the final interval, and exact rational arithmetic for reproducible demos. We measure **idealized arithmetic length** as \(L_{\mathrm{arith}} \approx -\log_2(\text{final width})\).

**Important distinction many courses bundle under “average codeword length vs \(N\)”:**

- **Arithmetic (here):** probabilities are reused **marginal letter-by-letter** inside every block; final width \(\propto \prod_t p(x_t)\). Corpus-average \(\frac{L_{\mathrm{arith}}}{N}\) approximates cross-entropy and is **nearly unchanged** when \(N\) changes (blocking only reallocates \(\sum -\log p\) across tags).
- **Huffman on length-\(N\) blocks (“extension coding”)** — one integer binary codeword per chunk: Kraft gives \(H(X_1,\ldots,X_N)\le \mathbb{E}[L]< H(X_1,\ldots,X_N)+1\). For i.i.d. letters, \(H(X_1,\ldots,X_N)=N H(X)\), so **per letter** \(H(X)\le \mathbb{E}[L]/N < H(X)+1/N\). Thus **\(\mathbb{E}[L]/N\) decreases toward \(H(X)\) as \(N\) grows** (the “+1 bit” slack is split across more source symbols).

Plots: arithmetic bits/symbol vs \(N\) (flat near \(H(X)\)); mean bits per arithmetic block vs \(N\cdot H(X)\); **\(H(X)+1/N\)** reference for block Huffman; optional empirical block-Huffman points only when chunk statistics are reliable (enough repeats).

---

## 1. How arithmetic coding works

### 1.1 Idea

Traditional Huffman codes assign whole numbers of bits to each symbol; arithmetic coding represents the **whole message** (or block) by a **single number** in \([0,1)\). Each symbol selects a subinterval whose width is proportional to its probability, so likely strings keep a wider final interval (fewer implied bits) and rare strings narrow it quickly.

### 1.2 Model: cumulative intervals

Let the alphabet be \(\{a,\ldots,z\}\), ordered and equipped with probabilities \(p_i\). Build disjoint half-open intervals \([\text{low}_i,\text{high}_i)\) whose lengths are \(p_i\) and which tile \([0,1)\). This is the **cumulative distribution** in interval form.

### 1.3 Interval refinement

Maintain \([L,H)\). For symbol \(s\) with model slice \([\ell_s,r_s)\),

\[
R = H - L,\quad H' = L + R\cdot r_s,\quad L' = L + R\cdot \ell_s.
\]

After encoding symbols \(x_1,\ldots,x_N\), the final width is

\[
W = \prod_{t=1}^{N} p(x_t)
\]

under a correct memoryless model (each step multiplies the scale by the chosen symbol’s probability).

### 1.4 Tag and idealized length

Any \(\tau \in [L_{\text{final}},H_{\text{final}})\) identifies the block under the known model and length \(N\). The implementation uses the **midpoint** tag for display. The **idealized** number of bits needed to specify a point in an interval of width \(W\) is \(-\log_2 W\) (up to \(O(1)\) rounding in a real binary expansion). The encoder returns this as `bits` \(\approx -\log_2 W\).

### 1.5 Decoding

Given \(\tau\), compute the normalized coordinate \(\dfrac{\tau - L}{H - L}\), find which cdf slice contains it, emit that symbol, and apply the **same** affine update as encoding. Repeat \(N\) times. **Block length \(N\) is side information** — the decoder must know when to stop.

---

## 2. Expected length: arithmetic vs block Huffman (why “\(N\)” is ambiguous)

For i.i.d. \(X\) with pmf \(p(x)\),

\[
H(X) = -\sum_{x\in\mathcal{X}} p(x)\log_2 p(x)\quad\text{(bits per symbol).}
\]

Arithmetic coding produces final width \(\prod_t p(X_t)\) when the model treats each \(X_t\) with the **same marginal slices**. Then

\[
-\log_2(\text{width})=\sum_{t=1}^N -\log_2 p(X_t),\quad
\mathbb{E}\Big[\frac{- \log_2(\text{width})}{N}\Big]=H(X).
\]

So **`L_{\mathrm{arith}}/N\) does not systematically fall when you increase grouping \(N\)**: you are summarizing self-information differently, not changing it.

By contrast, if you Huffman-code each **whole chunk** \(\,(X_1,\ldots,X_N)\,\) **as one source symbol**:

\[
N H(X) \,\le\, \mathbb{E}[L_{\mathrm{huff},\text{ block}}] \,<\, N H(X) + 1
\quad\Rightarrow\quad
H(X)\le \frac{\mathbb{E}[L_{\mathrm{huff},\text{ block}}]}{N} < H(X)+\frac{1}{N}.
\]

So **normalized Huffman expectation \(\mathbb{E}[L]/N\) decreases** as \(N\) grows—the classic “coding gets better when you take bigger blocks” statement applies to **integer-length prefix codes on supersymbols**.

The figure `bits_vs_blocksize.png` shows **arithmetic marginal** averages (approximately flat), the **\(H(X)+1/N\)** amortized Huffman-extension upper slack, plus **block-Huffman empirical** \(\mathbb{E}[L]/N\) only where almost all \(N\)-chunks are **not unique** on the excerpt (otherwise estimating a code from one-off strings is misleading).

---

## 3. Implementation notes

| Module | Responsibility |
| --- | --- |
| `utils.py` | `preprocess_text`, frequencies/probabilities, **exact rational cdf** (`Fraction`), `compute_entropy` |
| `encoder.py` | `arithmetic_encode` → tag, width, \(-\log_2(\text{width})\) |
| `decoder.py` | `arithmetic_decode`, verification |
| `analysis.py` | Block experiments, plots, optional Huffman baseline |
| `main.py` | CLI, trace demo, tables |

**Rational arithmetic:** `Fraction` avoids float underflow when \(N\) is large. **Laplace +1** smoothing keeps every letter’s interval nonempty.

---

## 4. Experiments: how “length” behaves with \(N\)

1. Clean English text → letters only (`cleaned_input.txt`).  
2. One smoothed probability model from the whole slice.  
3. Split the stream into **consecutive** blocks of length \(N\in\{1,2,5,10,20,50\}\).  
4. For each block: encode, record `bits` \(= -\log_2(\text{width})\), verify decode.  
5. Report **corpus-average bits/symbol** and **mean bits per full-length block** vs **\(N\cdot H(X)\)**.

**Figures** (`plots/`):

| Figure | What it shows |
| --- | --- |
| `bits_vs_blocksize.png` | Arithmetic **bits/symbol** ≈ flat; **\(H(X)+1/N\)** monotone reference for extension Huffman; empirical block Huffman points when reliable |
| `expected_bits_per_block_vs_blocksize.png` | Mean arithmetic **bits per block** vs \(N\) — tracks \(N\cdot H(X)\) |
| `entropy_vs_codes.png` | Entropy, Huffman \(\mathbb{E}[L]\), mean arithmetic bits/symbol |
| `compression_vs_blocksize.png` | Naive 8-bit ASCII vs arithmetic bits |
| `runtime_vs_blocksize.png` | Wall time for encoding passes |
| `frequency_histogram.png` | Letter counts |

---

## 5. Huffman variants (comparison only)

Classic **letter Huffman**: \(\mathbb{E}[\ell]\ge H(X)\) with strict gap possible from Kraft integrality — see `entropy_vs_codes.png`.

**Block Huffman**: code each disjoint \(N\)-tuple as one symbol ⇒ \(\mathbb{E}[L]/N\to H(X)\) from above as \(N\) increases (**codewords get shorter per letter** in expectation). Reporting this from finite text requires **repeated supersymbols** on the excerpt; duplicate-free subsamples falsely suggest sub-entropy rates—the code skips those \(N\) for the empirical series.

---

## 6. Worked example (`abc`)

```bash
python main.py --demo-string abc --length 3000 --no-plots
```

Prints each refinement step (float view of exact rationals).

---

## 7. Limitations

- Real channel bits need **quantizing** the tag plus metadata (length, model).  
- One global model ignores **nonstationarity**; adaptive counts would change the story.  
- Empirical Huffman-per-\(N\)-tuple rates need **many repeated supersymbols** on the excerpt; duplicates near 100% ⇒ the reported \(\mathbb{E}[L]/N\) is withheld (illusorily tiny).

---

## 8. References

1. C. E. Shannon, *A Mathematical Theory of Communication* (1948).  
2. T. M. Cover & J. A. Thomas, *Elements of Information Theory* (Wiley).  
3. D. MacKay, *Information Theory, Inference, and Learning Algorithms*.  
4. I. H. Witten, R. M. Neal, J. G. Cleary, “Arithmetic Coding for Data Compression,” *CACM* (1987).

---

## 9. Running the project

```bash
cd Arithmetic-Coding
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py --length 3000
```

Use `--no-plots` to skip matplotlib.

---

## Conclusion

Arithmetic coding nests intervals so **idealized \(\sum -\log p\)** aggregates like entropy; reshuffling contiguous **blocks does not materially change \(\frac{L_{\mathrm{arith}}}{N}\)** because the marginal model is reused every step inside each block—this is internally consistent coding, not proof that “entropy shrinks.” The story that **expected codeword bits per letter fall as \(N\) grows** belongs to **Huffman coding of \(N\)-grams** (integer slack amortized): \(H(X)\le \mathbb{E}[L]/N < H(X)+1/N\). Figures separate these two notions.

---

## 10. Viva preparation — selected Q&A

1. **What does each encoding step do?**  
   Affine map of the current interval into the symbol’s cdf slice; width multiplies by \(p(\text{symbol})\).

2. **Why is \(-\log_2(\text{width})\) called an idealized length?**  
   It is the information content of pointing inside an interval of that width before practical binary expansion / overhead.

3. **How should “average length vs \(N\)” behave?**  
   **Arithmetic (marginal):** \(\mathbb{E}[L_{\mathrm{arith}}/N]\approx H(X)\), flat vs \(N\). **Integer block Huffman:** \(\mathbb{E}[L]/N\) **decreases** toward \(H(X)\); bound \(H(X)+1/N\) makes the trend obvious without needing huge corpora.

4. **Why might empirical curves differ slightly from \(H(X)\)?**  
   Text is not exactly i.i.d. from the smoothed plug-in model; last **partial** blocks add small bias.

5. **Why must the decoder know \(N\)?**  
   Otherwise two different length-\(N\) extensions can share prefix bits of the same tag in finite precision.

*(Additional items from the previous full viva list remain valid for implementation and comparison questions.)*

---

## Appendix — Rubric function map

| Requested API | Location |
| --- | --- |
| `preprocess_text` | `utils.py` |
| `compute_frequencies` | `utils.compute_frequencies` |
| `compute_probabilities` | `utils.compute_probabilities` |
| `build_cumulative_intervals` / `build_intervals` | `utils.py` |
| `arithmetic_encode` | `encoder.py` |
| `arithmetic_decode` | `decoder.py` |
| `compute_entropy` | `utils.py` |
| `compute_average_bits` | `analysis.py` |
| `huffman_comparison` / `huffman_average_bits_per_symbol` | `analysis.py` |
| `huffman_block_average_bits_per_symbol` | `analysis.py` |
| `run_experiments` | `analysis.py` |
| `generate_plots` | `analysis.py` |

**Checklist:** Entropy from smoothed pmf; rational cdf partitions \([0,1)\); encoder/decoder round-trip; arithmetic **\(L_{\mathrm{arith}}/N\approx H\)** nearly flat vs \(N\); **\(NH\)** scales mean bits/block; **`H(X)+1/N`** reference for extension Huffman.
