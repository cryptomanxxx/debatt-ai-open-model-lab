# MMF-001: ternary products by adding, subtracting and skipping

Status: completed 2027-01-01. **Verdicts: H1, H2 and H3 supported.** The plan (question to resource cap) was committed as `a0e0394` before any code was written and has not been changed since.

In short: adding, subtracting and skipping gave exactly the same integers as multiplying. With a third of the weights zero it was still slower than an ordinary optimised float product on this CPU. A check after the run showed that one of our two implementations was needlessly slow for single vectors. The verdict survives that check, but the size of the gap does not.

## Question

Does evaluating a ternary-weight product `Y = W X` (weights −1, 0, +1) by adding, subtracting and skipping give exactly the same integers as a dense matrix product? If so, does it run faster than a dense floating-point product on an ordinary CPU?

## Hypotheses

- **H1, exactness** (`hypothesis`): every add/subtract/skip implementation agrees with the dense integer reference in every element, and performs exactly one addition per +1 weight, one subtraction per −1 weight and nothing per zero weight.
- **H2, operators** (`hypothesis`): the PyTorch implementation executes no matrix-multiplication operator, and the compiled one contains no vector-multiplication instruction.
- **H3, runtime** (`hypothesis`): with one third of the weights zero, as in uniformly random ternary weights, neither implementation is faster than PyTorch's dense 32-bit float product, although all multiplications and a third of the terms are gone.

## Method

**Numbers.** `W` is m×n with values in {−1, 0, +1}. `X` is n×B (B input vectors) with 8-bit integers, −128 to 127. Any partial sum is at most 128·n in size. A 32-bit accumulator is therefore safe up to n = 16,777,215, a 16-bit one up to n = 255, and 32-bit floats are exact up to n = 131,072. Code must reject other weights, mismatched shapes and sizes outside the bound.

**Implementations**

| Name | What it does | Role |
| --- | --- | --- |
| `reference` | NumPy dense product in 64-bit integers | truth for H1 |
| `scalar` | plain Python loops that count each operation | counts for H1 |
| `torch_events` | PyTorch: select the inputs of +1 and −1 weights, sum each group per output, subtract | H1, H2, H3 |
| `compiled` | Numba: per output row, add or subtract the selected input rows | H1, H2, H3 |
| `compiled_mul` | `compiled`, but multiplying by the stored ±1 | separates "no multiplication" from "skip zeros" |
| `dense_float` | `torch.mm` in 32-bit floats | runtime baseline |

**Exactness cases.** Small hand-written cases; all 81 rows of four ternary weights against all 625 inputs from {−128, −1, 0, 1, 127}⁴; the extreme all −1 weights with all −128 inputs; and random cases with (m, n) in {(1,1), (1,7), (7,1), (64,64), (128,512), (512,128), (1024,1024)}, zero fraction in {0, 1/3, 0.5, 0.9, 0.99, 1}, seeds 0 to 4 and B = 32. Plus and minus are equally likely. `scalar` runs on one input vector of each random case, the others on all 32.

**Operators.** `torch.profiler` for the PyTorch code. For Numba, the generated machine code is searched for vector multiplications (`vpmul*`, `vmul*`, `pmul*`, `mul[ps]s`, `vfm*`, `vpdp*`). `dense_float` and `compiled_mul` are positive controls: the method must find their multiplications.

**Runtime.** One thread. Square matrices of size 256 and 1024, B in {1, 64}, zero fraction in {1/3, 0.5, 0.9, 0.99}, seeds 0 to 4. Preparing weights and converting input types is not timed. After a warm-up, 30 timed samples per implementation, interleaved, each long enough to last about 2 ms or more. The ratio is median time of an implementation over median time of `dense_float`, per seed. An implementation is *faster* if the ratio is below 0.95 for all five seeds, *slower* if above 1.05 for all five, otherwise *inconclusive*.

Storage needed for the weights is also reported.

## Success criterion

- **H1** supported if there are zero mismatches and zero count errors in all cases; otherwise not supported.
- **H2** supported if nothing is found in `torch_events` and `compiled` and both positive controls are found. If a control fails, inconclusive.
- **H3** supported if both implementations are *slower* at zero fraction 1/3, size 1024, for both batch sizes. Not supported if either is *faster* in either. Otherwise inconclusive.

Other sizes, zero fractions and `compiled_mul` are secondary and descriptive.

**Resource cap:** 4 CPU cores, 30 minutes, no cost.

## Results

All values are `measured` (software runs on CPU). Operation counts are algorithmic, not energy or runtime.

**H1, exactness: supported.** No mismatch in any of the 213 cases. Each of the four fast implementations was compared on 1,718,157 output elements, `scalar` on 102,747. `scalar` ran 840 matrix-vector products without a count error:

| Dense reference | Additions | Subtractions | Skipped |
| --- | --- | --- | --- |
| 35,721,432 MACs | 6,805,969 | 6,809,262 | 22,106,201 |

The share skipped only reflects the zero fractions we chose. Counting starts from an accumulator of zero.

**H2, operators: supported.** On a 1024×1024 matrix with 64 vectors, the profiler recorded one `aten::mm` for `dense_float` and no multiplication operator for `torch_events` (`index_select`, `index_add_`, `sub_` and memory handling). The machine code of `compiled` had no vector multiplication; that of `compiled_mul` had 30 `vpmulld`, so the search works. What remains: `compiled` has 22 scalar integer multiplications. The split by width in `diagnosis.json` finds only 64-bit ones, which fits address calculation on 32-bit data.

**H3, runtime: supported.** Ratio of median time to `dense_float`, median of five seeds (lowest to highest). Above 1 is slower.

| Size 1024 | Zeros | `torch_events` | `compiled` | `compiled_mul` |
| --- | --- | --- | --- | --- |
| 1 vector | 1/3 | 251 (245–252) | 9.4 (9.2–9.6) | 13.8 (13.5–14.1) |
| | 0.5 | 183 (175–193) | 7.0 (6.6–7.1) | 10.1 (9.6–10.3) |
| | 0.9 | 40 (38–40) | 1.57 (1.51–1.58) | 2.13 (2.03–2.13) |
| | 0.99 | 4.0 (3.9–4.3) | 0.11 (0.11–0.12) | 0.19 (0.19–0.20) |
| 64 vectors | 1/3 | 61 (59–62) | 4.2 (3.4–4.7) | 4.4 (3.9–5.0) |
| | 0.5 | 46 (44–54) | 3.1 (3.0–3.6) | 3.3 (3.2–3.9) |
| | 0.9 | 6.8 (6.7–7.9) | 0.61 (0.49–0.72) | 0.68 (0.59–0.88) |
| | 0.99 | 0.70 (0.70–0.82) | 0.07 (0.06–0.07) | 0.07 (0.07–0.08) |

The rows with 1/3 zeros decide H3; the others are descriptive. At 1/3 zeros and size 1024, `dense_float` took 0.17 ms for one vector and 1.5 ms for 64. Size 256 is in `summary.json`.

**What made it faster: skipping or not multiplying?** At 64 vectors and size 1024, `compiled` and `compiled_mul` could not be separated at any zero fraction (*inconclusive*), while going from 1/3 to 99 % zeros made both many times faster. There, the gain came mainly from skipping. For one vector, `compiled` took 0.58 to 0.74 times as long as `compiled_mul`, but the latter also has to load the stored weights, so this is not the effect of multiplication alone.

**Storage.** At size 1024 with 1/3 zeros, the weights took 4.19 MB as dense floats, 2.80 MB in `compiled` and 5.59 MB in `torch_events`. Storing positions is thus far from the 0.26 MB that two bits per weight would need (calculated, not implemented).

### Check after the run: was our kernel unnecessarily slow?

Not preregistered (`diagnose.py`). The 22 remaining multiplications raised the suspicion that `compiled` is held back by its indexing when there is one vector. A variant, `flat`, reads a plain vector with unsigned indices and sums the two groups separately. It also matched the reference exactly. Range of the ratio to `dense_float` over five seeds, size 1024, one vector:

| Zeros | `compiled`, repeated | `flat` |
| --- | --- | --- |
| 1/3 | 8.4–9.3 | 1.70–1.88 |
| 0.5 | 7.1–7.4 | 1.42–1.47 |
| 0.9 | 1.3–1.6 | 0.26–0.31 |
| 0.99 | 0.10–0.12 | 0.06–0.07 |

So about four fifths of `compiled`'s time for one vector at 1/3 zeros was our implementation, not the method. H3 would still hold with `flat`, but at 90 % zeros the conclusion turns from slower to faster. Read the ratios as properties of these programs, not of ternary arithmetic.

## Limitations

- Exactness was tested, not proven, for the listed shapes, 8-bit inputs and these programs. It covers the product only: no training, normalisation, activation or whole model.
- H3 concerns these implementations on one CPU, an Intel Xeon at 2.60 GHz with AVX-512, in one thread. The machine was virtual. Better kernels, as the check shows, or packed bits may change the outcome.
- The baseline is 32-bit float. A dense 8-bit integer product, which this CPU supports in hardware, was not measured and could be a stronger baseline.
- The profiler shows operators, not instructions. PyTorch's own addition accepts a scaling factor and may multiply internally; we did not inspect its machine code.
- Weights were random with equal shares of +1 and −1. Ternary weights from a trained model may have other patterns and zero fractions.
- Time to prepare weights and convert inputs is excluded. Peak memory and energy were not measured.
- The bounds are the range over five seeds on one machine, not confidence intervals.

## Next step

MMF-002 in the [track's list](../../docs/neuromorphic-matmul-free.md): pack ternary weights into bits and compare with a dense 8-bit integer baseline.

## Reproduce

Set up the environment as in [docs/tools.md](../../docs/tools.md), then, in this folder:

```bash
export OMP_NUM_THREADS=1
python run.py          # 2 minutes
python diagnose.py     # 15 seconds
python -m pytest -q
```

Python 3.11.18, torch 2.6.0+cpu (MKL), Numba 0.68.1, NumPy 2.4.6. Seeds 0 to 4, combined with shape and zero fraction as in the code. Model revision and workflow run: not applicable, there is no model and the run took place in the agent's session.

Files in `results/`: `summary.json` (verdicts, ratios, environment), `exactness.json`, `operators.json`, `runtime.json` (quartiles per seed), `diagnosis.json`.
