# MMF-001: ternary products by adding, subtracting and skipping

Status: planned 2027-01-01, not yet run.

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
