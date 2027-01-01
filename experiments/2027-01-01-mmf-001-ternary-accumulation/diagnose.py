"""Post-hoc check, not preregistered: is `compiled` slow for one input vector only because of its indexing?

`flat` takes a plain vector and unsigned indices, so the inner loop needs no address multiplication
and no handling of negative indices. Writes results/diagnosis.json.
"""
import json
import re
import statistics
from pathlib import Path

import numba
import numpy as np
import torch

from mmf001 import Compiled, DenseFloat, add_subtract, random_inputs, random_weights, reference
from run import MULTIPLY, SEEDS, timed


@numba.njit
def add_subtract_flat(x, columns, middle, ends, out):
    for i in range(out.shape[0]):
        plus = np.int32(0)
        for c in columns[ends[i]:middle[i]]:
            plus += x[c]
        minus = np.int32(0)
        for c in columns[middle[i]:ends[i + 1]]:
            minus += x[c]
        out[i] = plus - minus


class Flat(Compiled):
    def __init__(self, weights):
        super().__init__(weights)
        self.columns = self.columns.astype(np.uint32)

    def prepare(self, x):
        return x[:, 0].astype(np.int32)

    def __call__(self, x):
        out = np.empty(self.m, np.int32)
        add_subtract_flat(x, self.columns, self.middle, self.ends, out)
        return out


def multiplications(kernel):
    assembly = "\n".join(kernel.inspect_asm(s) for s in kernel.signatures)
    return {"vector": len(MULTIPLY.findall(assembly)),
            "imul_32_bit": len(re.findall(r"^\s*imull\b", assembly, re.M)),
            "imul_64_bit": len(re.findall(r"^\s*imulq\b", assembly, re.M)),
            "imul_all": len(re.findall(r"^\s*imul\w*\b", assembly, re.M)),
            "gathers": len(re.findall(r"^\s*vpgather\w*\b", assembly, re.M))}


if __name__ == "__main__":
    torch.set_num_threads(1)
    cells, mismatches = [], 0
    for size in (256, 1024):
        for zero in (1 / 3, 0.5, 0.9, 0.99):
            ratios = {"compiled": [], "flat": []}
            for seed in SEEDS:
                rng = np.random.default_rng([seed, size, 1, round(zero * 1000)])
                w, x = random_weights((size, size), zero, rng), random_inputs((size, 1), rng)
                models = {"dense_float": DenseFloat(w), "compiled": Compiled(w), "flat": Flat(w)}
                inputs = {n: m.prepare(x) for n, m in models.items()}
                mismatches += int((models["flat"](inputs["flat"]) != reference(w, x)[:, 0]).sum())
                loops = {n: max(1, int(0.002 / min(timed(m, inputs[n], 3) for _ in range(5))) + 1)
                         for n, m in models.items()}
                samples = {n: [] for n in models}
                for _ in range(30):
                    for n, m in models.items():
                        samples[n].append(timed(m, inputs[n], loops[n]))
                base = statistics.median(samples["dense_float"])
                for n in ratios:
                    ratios[n].append(round(statistics.median(samples[n]) / base, 3))
            cells.append({"size": size, "batch": 1, "zero_fraction": zero, "ratio_to_dense_float": ratios})
    result = {"flat_mismatches": mismatches, "cells": cells,
              "multiplication_instructions": {"compiled": multiplications(add_subtract),
                                              "flat": multiplications(add_subtract_flat)}}
    (Path(__file__).parent / "results" / "diagnosis.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result))
