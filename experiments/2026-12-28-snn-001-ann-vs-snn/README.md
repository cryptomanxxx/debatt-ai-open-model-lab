# SNN-001: small spiking network versus dense networks on row-by-row digits

Status: completed 2026-12-28. **Verdict: not supported.** The plan (question to resource cap) was committed as `a14f662` before the run and has not been changed since.

In short: every spiking network was clearly less accurate than the dense network and used at least five times as many synaptic operations. This says something about this design and training recipe on this task, not about spiking networks in general.

## Question

On a small temporal classification task, can a recurrent leaky integrate-and-fire (LIF) network stay within 2 percentage points of the accuracy of a dense network with the same number of parameters, while needing fewer effective synaptic operations per classified image?

## Hypothesis

`hypothesis`: yes, for at least one of the three preregistered time-step counts.

## Method

**Data.** `sklearn.datasets.load_digits` (1,797 images of 8×8 pixels, 10 classes, bundled with scikit-learn 1.9.1), pixels divided by 16. A sequence model reads one row of 8 pixels at a time, top to bottom.

**Models**, all with about 18,800 parameters in 32-bit floats:

| Name | Architecture | Input |
| --- | --- | --- |
| `mlp` (primary baseline) | 64-104-104-10, ReLU | whole image at once |
| `gru` (secondary baseline) | GRU with 73 units, linear readout of the last state | 8 rows |
| `snn_k1`, `snn_k2`, `snn_k4` | 128 recurrent LIF neurons (snnTorch `Leaky`, reset by subtraction, threshold 1, one learned decay starting at 0.9, arctan surrogate gradient), linear readout summed over time | 8 rows, each held for k steps: 8, 16 or 32 time steps |
| `linear` (sanity check) | scikit-learn logistic regression, default settings | whole image at once |

Pixels enter the SNN as graded currents, so there is no spike encoder. All models receive the same pixel values. The MLP must buffer the image; the others can stream.

**Splits.** Five stratified folds (shuffle seed 0). Each fold is the test set once, so every image is tested exactly once per training seed. Within the remaining images, a stratified 20 % (seed 0) is validation and the rest is training. Final models are trained on the training part only.

**Training.** Adam, batch size 64, 60 epochs, cross-entropy, final weights, no early stopping. Same number of updates for every network.

**Tuning.** Per fold and network, on validation only, with seed 100: learning rate in {0.001, 0.005} and activity penalty in {0, 0.1, 1}. The penalty multiplies the mean spike rate (SNN) or the mean ReLU activation (MLP), so both get the same chance to become sparse. The GRU has no sparse activation and is tuned on learning rate only. Rule: among configurations within 1 percentage point of the best validation accuracy, take the one with the fewest effective operations; ties go to higher accuracy, then grid order.

**Final runs.** Training seeds 0 to 4 in each fold: 25 models per network.

**Operation counts per image.** Multiplications by a zero input, zero activation or absent spike are skipped, in every network alike.

- Synaptic operations: weight-times-input products (MACs) plus weight additions caused by a spike (ACs), counted one for one. For the SNN the input current of a row is computed once and reused for k steps. A spike costs 128 recurrent additions, unless it occurs in the last step, plus 10 readout additions.
- State updates (decay multiplications, current additions, thresholds, resets), GRU element-wise products and bias additions are not synaptic operations. Neuron updates are reported separately.
- Dense MACs, without any skipping, are also reported.

**Also measured:** CPU latency for batch sizes 1 and 360 on one thread, and the operators that PyTorch executed.

## Success criterion

The primary comparison is each `snn_k*` against `mlp`, on test images. Accuracy difference and operation ratio (total SNN operations / total MLP operations) are averaged over seeds, with bounds from 10,000 paired bootstrap resamples over both images and seeds (seed 0). Bounds are one-sided at 5 % / 3 because three step counts are tried.

- **Supported:** for some k, the lower bound of the accuracy difference is above −2 points and the upper bound of the operation ratio is below 1.
- **Not supported:** for every k, the upper bound of the accuracy difference is below −2 points or the lower bound of the operation ratio is above 1.
- **Inconclusive:** anything else.

Comparisons with `gru` and `linear` are secondary and do not change the verdict.

**Resource cap:** 4 CPU cores, 90 minutes, no cost.

## Results

All values are `measured` (software runs on CPU). Operations are algorithmic counts, not energy or runtime. Bounds are the preregistered one-sided bounds, here at 1.67 %.

| Network | Test accuracy, mean of 5 seeds | Effective synaptic operations per image | Dense MACs per image | Neuron updates per image |
| --- | --- | --- | --- | --- |
| `mlp` | 97.9 % | 4,403 | 18,512 | – |
| `gru` | 97.0 % | 119,797 | 142,642 | – |
| `snn_k1` | 89.9 % | 22,867 | 149,504 | 1,024 |
| `snn_k2` | 90.1 % | 44,897 | 299,008 | 2,048 |
| `snn_k4` | 73.5 % | 101,791 | 598,016 | 4,096 |
| `linear` | 96.3 % | 327 | 640 | – |

| Against `mlp` | Accuracy difference, points | Operation ratio |
| --- | --- | --- |
| `snn_k1` | −8.0 (−9.2 to −6.9) | 5.2 (5.0 to 5.4) |
| `snn_k2` | −7.8 (−9.1 to −6.6) | 10.2 (9.8 to 10.6) |
| `snn_k4` | −24.4 (−27.2 to −22.1) | 23.1 (21.6 to 24.9) |

Each comparison fails both conditions, so the hypothesis is not supported.

**Against the streaming baseline.** `snn_k1` needed 0.19 times the synaptic operations of `gru` (0.18 to 0.20), but was 7.1 points less accurate (6.0 to 8.3). That is a trade-off, not a saving at equal quality.

**The task is easy.** Logistic regression beat every spiking network with 327 operations.

**Why this 128-neuron SNN cannot win on operations here.** The mean image has 32.7 nonzero pixels. Sending them to 128 neurons costs 4,184 operations, 95 % of the whole MLP budget. The remainder pays for 1.6 spikes per image; `snn_k1` used 168. The activity penalty also made the MLP sparse: on average 4 % of its hidden units were active. This break-even calculation was added after seeing the results.

**CPU latency**, median (quartiles) in milliseconds, one thread, Intel Xeon at 2.10 GHz, untrained weights:

| Network | Batch 1 | Batch 360 |
| --- | --- | --- |
| `mlp` | 0.065 (0.062–0.072) | 0.40 (0.38–0.44) |
| `gru` | 0.24 (0.22–0.26) | 3.2 (3.2–3.3) |
| `snn_k1` | 1.39 (1.36–1.43) | 5.8 (5.7–6.0) |
| `snn_k2` | 2.57 (2.53–2.62) | 11.5 (11.3–12.1) |
| `snn_k4` | 4.92 (4.79–5.52) | 29.6 (22.0–31.1) |

**Executed operators.** The SNNs are not MatMul-free. The profiler recorded one dense `aten::mm` per time step (8, 16 and 32) and 9 `aten::addmm` per image, so this implementation gains nothing from sparse spikes. The effective counts describe an event-driven implementation; the tests check them against one in plain Python.

**Memory.** Parameters take 74,920 (`mlp`), 75,668 (`gru`) and 75,308 (`snn_*`) bytes. Peak process memory was 349 MB for all networks together, so it cannot be attributed to a network.

### Exploratory check of the low SNN accuracy

Not preregistered, one seed, training and validation images of fold 0 only (`diagnose.py`).

- `snn_k4` did not even fit its training images (72 to 86 %). Its gradient norm had a median of 106 with the planned recipe, against 1.9 for `snn_k1`. Its result is therefore a training failure and says little about 32 time steps as such.
- `snn_k1` and `snn_k2` fitted the training images (93 to 98 %) but reached only 87 to 92 % on validation, so they mainly generalised worse.
- Gradient clipping and ten times smaller recurrent starting weights did not close the gap for any step count.

## Limitations

- One small dataset of 13 writers. Folds are random, so the same writer can be in training and test; accuracy for new writers may be lower.
- One SNN design, one width and a small tuning grid. A better-trained or differently structured SNN could score higher. The SNN mostly chose the higher learning rate, the edge of the grid.
- The MLP sees the whole image at once and must buffer it. Where buffering is impossible, `gru` is the relevant comparison.
- The bounds cover images and training seeds, not the choice of folds, tuning seed or dataset.
- Synaptic operations count MACs and ACs equally. An AC can be cheaper in hardware; no energy was measured or modelled. Neuron updates are listed but not included.
- Latency depends on this PyTorch implementation and machine. Training times in `runs.json` were recorded with four processes in parallel and are only indicative.

## Next step

MMF-001, the next question in the [track's list](../../docs/neuromorphic-matmul-free.md). If SNNs are revisited, choose a task where the input itself is sparse in time and a linear model fails, and fix training stability on validation data first.

## Reproduce

Set up the environment as in [docs/tools.md](../../docs/tools.md), then, in this folder:

```bash
export OMP_NUM_THREADS=1
python run.py          # 10 minutes on 4 cores
python analyse.py
python profile_cpu.py
python diagnose.py     # 1 minute
python -m pytest -q
```

Python 3.11.18, torch 2.6.0+cpu, snnTorch 1.0.0, scikit-learn 1.9.1, NumPy 2.4.6. Seeds: folds and validation 0, tuning 100, training 0 to 4, bootstrap 0. Model revision and workflow run: not applicable, the networks are trained from scratch in the agent's session. The training code is that of commit `a14f662`; `analyse.py` was later extended with the break-even calculation and averages, which left the comparisons unchanged.

Files in `results/`: `summary.json` (accuracy, operations and comparisons), `tuning.json`, `runs.json` (each trained model), `test_outputs.npz` (prediction and operations per image and seed), `profile.json`, `diagnosis.json`.
