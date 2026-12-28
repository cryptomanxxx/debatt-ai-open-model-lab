"""Exploratory follow-up, not preregistered: why do the spiking networks score low?

Uses training and validation images of fold 0 only, seed 100. Compares the planned training with two
changes, alone and together: ten times smaller recurrent starting weights, and gradient clipping at norm 1.
Writes results/diagnosis.json.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import torch
from torch.nn import functional as F

from snn001 import BATCH, EPOCHS, TUNING_SEED, build, evaluate, load, split


def attempt(job):
    name, scale, clip = job
    torch.set_num_threads(1)
    x, y = load()
    fit, validation, _ = split(y, 0)
    torch.manual_seed(TUNING_SEED)
    model = build(name)
    with torch.no_grad():
        model.recurrent.weight.mul_(scale)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    images, labels = torch.from_numpy(x[fit]), torch.from_numpy(y[fit])
    norms = []
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(images)).split(BATCH):
            loss = F.cross_entropy(model(images[batch])[0], labels[batch])
            optimizer.zero_grad()
            loss.backward()
            norms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip or float("inf"))))
            optimizer.step()
    norms = sorted(norms)
    result = dict(network=name, recurrent_scale=scale, clip=clip, learning_rate=0.005, penalty=0.0,
                  median_gradient_norm=norms[len(norms) // 2], largest_gradient_norm=norms[-1])
    for part, index in (("training", fit), ("validation", validation)):
        predicted, operations, activity = evaluate(model, x[index])
        result[part] = dict(accuracy=float((predicted == y[index]).mean()), operations=float(operations.mean()),
                            spike_rate=activity)
    return result


if __name__ == "__main__":
    jobs = [(n, s, c) for n in ("snn_k4", "snn_k2", "snn_k1") for s in (1.0, 0.1) for c in (None, 1.0)]
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(attempt, jobs))
    (Path(__file__).parent / "results" / "diagnosis.json").write_text(json.dumps(results, indent=1) + "\n")
    for r in results:
        print(json.dumps(r))
