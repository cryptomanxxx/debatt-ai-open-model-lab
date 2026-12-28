# SNN-001: small spiking network versus dense networks on row-by-row digits

Status: planned. This plan was committed before any model was trained; results are added below it afterwards.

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
