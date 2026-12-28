"""Tune, train and test every network. Writes results/tuning.json, runs.json and test_outputs.npz."""

import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import sklearn
import snntorch
import torch
from sklearn.linear_model import LogisticRegression

from snn001 import FOLDS, NETWORKS, SEEDS, TUNING_SEED, build, choose, evaluate, grid, load, split, train

OUT = Path(__file__).parent / "results"


def tune(job):
    name, fold, rate, penalty = job
    torch.set_num_threads(1)
    x, y = load()
    fit, validation, _ = split(y, fold)
    model = train(name, x[fit], y[fit], rate, penalty, TUNING_SEED)
    predicted, operations, activity = evaluate(model, x[validation])
    return dict(network=name, fold=fold, rate=rate, penalty=penalty, activity=activity,
                accuracy=float((predicted == y[validation]).mean()), operations=float(operations.mean()))


def final(job):
    name, fold, seed, rate, penalty = job
    torch.set_num_threads(1)
    x, y = load()
    fit, _, test = split(y, fold)
    start = time.perf_counter()
    model = train(name, x[fit], y[fit], rate, penalty, seed)
    seconds = time.perf_counter() - start
    predicted, operations, activity = evaluate(model, x[test])
    beta = float(model.neuron.beta) if name.startswith("snn") else None
    record = dict(network=name, fold=fold, seed=seed, rate=rate, penalty=penalty, activity=activity, beta=beta,
                  accuracy=float((predicted == y[test]).mean()), operations=float(operations.mean()),
                  train_seconds=round(seconds, 2))
    return record, test, predicted, operations


def main():
    start = time.time()
    OUT.mkdir(exist_ok=True)
    x, y = load()
    # Slowest networks first, so the four workers finish together.
    order = NETWORKS[::-1]
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        trials = list(pool.map(tune, [(n, f, *c) for n in order for f in range(FOLDS) for c in grid(n)]))
        chosen = {(n, f): choose([t for t in trials if (t["network"], t["fold"]) == (n, f)])
                  for n in NETWORKS for f in range(FOLDS)}
        jobs = [(n, f, s, chosen[n, f]["rate"], chosen[n, f]["penalty"])
                for n in order for f in range(FOLDS) for s in SEEDS]
        finals = list(pool.map(final, jobs))

    arrays = {"labels": y.astype(np.uint8)}
    for name in NETWORKS:
        arrays[f"{name}_predicted"] = np.full((len(SEEDS), len(y)), 255, np.uint8)
        arrays[f"{name}_operations"] = np.zeros((len(SEEDS), len(y)), np.int32)
    for record, test, predicted, operations in finals:
        arrays[f"{record['network']}_predicted"][record["seed"], test] = predicted
        arrays[f"{record['network']}_operations"][record["seed"], test] = operations
    linear = np.full(len(y), 255, np.uint8)
    for fold in range(FOLDS):
        fit, _, test = split(y, fold)
        linear[test] = LogisticRegression().fit(x[fit], y[fit]).predict(x[test])
    arrays["linear_predicted"] = linear[None]
    arrays["linear_operations"] = ((x != 0).sum(1) * 10).astype(np.int32)[None]
    np.savez_compressed(OUT / "test_outputs.npz", **arrays)

    environment = dict(python=platform.python_version(), torch=torch.__version__, snntorch=snntorch.__version__,
                       sklearn=sklearn.__version__, numpy=np.__version__, machine=platform.machine(),
                       wall_minutes=round((time.time() - start) / 60, 1))
    parameters = {n: sum(p.numel() for p in build(n).parameters()) for n in NETWORKS}
    (OUT / "tuning.json").write_text(json.dumps(trials, indent=1) + "\n")
    (OUT / "runs.json").write_text(json.dumps(
        dict(environment=environment, parameters=parameters, runs=[r[0] for r in finals]), indent=1) + "\n")


if __name__ == "__main__":
    main()
