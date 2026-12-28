"""Turn results/test_outputs.npz into results/summary.json, following the rule in README.md."""

import json
from pathlib import Path

import numpy as np

from snn001 import NETWORKS, build

OUT = Path(__file__).parent / "results"
STEP_COUNTS = ("snn_k1", "snn_k2", "snn_k4")
RESAMPLES, MARGIN, ALPHA = 10_000, -0.02, 0.05 / 3


def bootstrap(correct, operations, base_correct, base_operations, rng):
    """One-sided bounds, resampling images and training seeds with the pairing kept."""
    seeds, images = correct.shape
    differences, ratios = np.empty(RESAMPLES), np.empty(RESAMPLES)
    for i in range(RESAMPLES):
        # A seed or image drawn n times gets weight n, which equals resampling the arrays.
        s = np.bincount(rng.integers(seeds, size=seeds), minlength=seeds)
        w = np.bincount(rng.integers(images, size=images), minlength=images)
        differences[i] = s @ (correct - base_correct) @ w / (seeds * images)
        ratios[i] = (s @ operations @ w) / (s @ base_operations @ w)
    return [np.quantile(v, [ALPHA, 1 - ALPHA]).tolist() for v in (differences, ratios)]


def verdict(comparisons):
    if any(c["difference_bounds"][0] > MARGIN and c["ratio_bounds"][1] < 1 for c in comparisons):
        return "supported"
    if all(c["difference_bounds"][1] < MARGIN or c["ratio_bounds"][0] > 1 for c in comparisons):
        return "not supported"
    return "inconclusive"


def mean(values):
    return sum(values) / len(values)


def spike_budget(mlp_operations, linear_operations):
    """Spikes per image the SNN could afford and still match the MLP, given its unavoidable input cost."""
    hidden = build("snn_k1").hidden
    input_operations = linear_operations / 10 * hidden  # the linear model spends 10 per nonzero pixel
    return dict(input_operations=input_operations,
                spikes=(mlp_operations - input_operations) / (hidden + 10))


def tuning_table(trials):
    keys = sorted({(t["network"], t["rate"], t["penalty"]) for t in trials})
    return [dict(network=n, rate=r, penalty=p,
                 **{field: mean([t[field] for t in trials if (t["network"], t["rate"], t["penalty"]) == (n, r, p)])
                    for field in ("accuracy", "operations", "activity")}) for n, r, p in keys]


def main():
    data = np.load(OUT / "test_outputs.npz")
    correct = {n: (data[f"{n}_predicted"] == data["labels"]).astype(float) for n in (*NETWORKS, "linear")}
    operations = {n: data[f"{n}_operations"].astype(float) for n in correct}
    networks = {}
    for name in correct:
        per_seed = correct[name].mean(1)
        networks[name] = dict(accuracy=per_seed.mean(), accuracy_per_seed=per_seed.tolist(),
                              operations=operations[name].mean(),
                              dense_macs=640 if name == "linear" else build(name).dense_macs())
        if name in STEP_COUNTS:
            networks[name]["neuron_updates"] = build(name).neuron_updates()
    runs = json.loads((OUT / "runs.json").read_text())["runs"]
    for name in NETWORKS:
        own = [r for r in runs if r["network"] == name]
        networks[name]["activity"] = mean([r["activity"] for r in own])
        if name in STEP_COUNTS:
            networks[name]["spikes"] = networks[name]["activity"] * networks[name]["neuron_updates"]
    rng = np.random.default_rng(0)
    comparisons = {}
    for baseline in ("mlp", "gru"):
        for name in STEP_COUNTS:
            bounds = bootstrap(correct[name], operations[name], correct[baseline], operations[baseline], rng)
            comparisons[f"{name} vs {baseline}"] = dict(
                difference=correct[name].mean() - correct[baseline].mean(), difference_bounds=bounds[0],
                ratio=operations[name].mean() / operations[baseline].mean(), ratio_bounds=bounds[1])
    result = dict(verdict=verdict([comparisons[f"{n} vs mlp"] for n in STEP_COUNTS]),
                  networks=networks, comparisons=comparisons,
                  spike_budget_to_match_mlp=spike_budget(networks["mlp"]["operations"],
                                                         networks["linear"]["operations"]),
                  validation_means=tuning_table(json.loads((OUT / "tuning.json").read_text())))
    (OUT / "summary.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
