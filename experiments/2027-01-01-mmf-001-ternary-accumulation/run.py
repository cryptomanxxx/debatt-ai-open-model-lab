"""Run MMF-001: exactness, operators, runtime. Writes results/*.json."""
import collections
import itertools
import json
import platform
import re
import statistics
import sys
import time
from pathlib import Path

import numba
import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

from mmf001 import (IMPLEMENTATIONS, add_subtract, evaluate, multiply_add, random_inputs,
                    random_weights, reference)
from mmf001_scalar import ternary_product

RESULTS = Path(__file__).parent / "results"
SEEDS = range(5)
SHAPES = [(1, 1), (1, 7), (7, 1), (64, 64), (128, 512), (512, 128), (1024, 1024)]
ZERO_FRACTIONS = [0, 1 / 3, 0.5, 0.9, 0.99, 1]
MULTIPLY = re.compile(r"^\s*(v?pmul\w*|v?mul[ps][sd]|vfn?m\w+|vpdp\w+)\b", re.M)
MATMUL_OPERATORS = {"mm", "addmm", "matmul", "bmm", "baddbmm", "addbmm", "mv", "addmv", "addmv_", "dot", "vdot",
                    "linear", "einsum", "inner", "tensordot", "mul", "mul_", "addcmul", "addcmul_"}


def exactness():
    def cases():
        yield "fixed", np.array([[1, -1, 0], [0, 0, 0], [-1, -1, 1]], np.int8), np.array(
            [[5, -128], [7, 127], [-3, 0]], np.int8)
        yield "exhaustive", np.array(list(itertools.product((-1, 0, 1), repeat=4)), np.int8), np.array(
            list(itertools.product((-128, -1, 0, 1, 127), repeat=4)), np.int8).T
        yield "extreme", np.full((2, 1024), -1, np.int8), np.full((1024, 3), -128, np.int8)
        for shape, zero, seed in itertools.product(SHAPES, ZERO_FRACTIONS, SEEDS):
            rng = np.random.default_rng([seed, *shape, round(zero * 1000)])
            yield "random", random_weights(shape, zero, rng), random_inputs((shape[1], 32), rng)

    totals = collections.defaultdict(collections.Counter)
    count_errors = 0
    counted = collections.Counter()
    for group, w, x in cases():
        truth = reference(w, x)
        totals[group]["cases"] += 1
        totals[group]["elements_per_implementation"] += truth.size
        for name in IMPLEMENTATIONS:
            result = evaluate(name, w, x)
            assert result.shape == truth.shape
            totals[group][f"mismatches_{name}"] += int((result != truth).sum())
        # The scalar version takes one vector of each random case and every vector of the others.
        vectors = 1 if group == "random" else x.shape[1]
        expected = {"additions": int((w == 1).sum()), "subtractions": int((w == -1).sum()),
                    "skipped": int((w == 0).sum())}
        for b in range(vectors):
            result, counts = ternary_product(w.tolist(), x[:, b].tolist())
            totals[group]["mismatches_scalar"] += int((np.array(result) != truth[:, b]).sum())
            totals[group]["elements_scalar"] += len(result)
            count_errors += counts != expected
            counted["products"] += 1
            counted["dense_macs"] += w.size
            counted.update(counts)
    return {"groups": totals, "count_errors": count_errors, "counted": counted}


def operators():
    rng = np.random.default_rng(0)
    w, x = random_weights((1024, 1024), 1 / 3, rng), random_inputs((1024, 64), rng)
    found = {}
    for name in ("dense_float", "torch_events"):
        model = IMPLEMENTATIONS[name](w)
        ready = model.prepare(x)
        with profile(activities=[ProfilerActivity.CPU]) as trace:
            model(ready)
        calls = {e.key: e.count for e in trace.key_averages()}
        found[name] = {"operators": calls, "multiplications": {
            k: v for k, v in calls.items() if k.removeprefix("aten::") in MATMUL_OPERATORS}}
    for name, kernel in (("compiled", add_subtract), ("compiled_mul", multiply_add)):
        evaluate(name, w, x)
        assembly = "\n".join(kernel.inspect_asm(s) for s in kernel.signatures)
        found[name] = {"vector_multiplications": collections.Counter(MULTIPLY.findall(assembly)),
                       "scalar_integer_multiplications": len(re.findall(r"^\s*imul\w*\b", assembly, re.M)),
                       "vector_additions": len(re.findall(r"^\s*v?padd\w*\b", assembly, re.M)),
                       "vector_subtractions": len(re.findall(r"^\s*v?psub\w*\b", assembly, re.M))}
    return found


def timed(model, x, loops):
    start = time.perf_counter()
    for _ in range(loops):
        model(x)
    return (time.perf_counter() - start) / loops


def runtime():
    rows = []
    for size, batch, zero in itertools.product((256, 1024), (1, 64), ZERO_FRACTIONS[1:5]):
        for seed in SEEDS:
            rng = np.random.default_rng([seed, size, batch, round(zero * 1000)])
            w, x = random_weights((size, size), zero, rng), random_inputs((size, batch), rng)
            models = {n: c(w) for n, c in IMPLEMENTATIONS.items()}
            inputs = {n: m.prepare(x) for n, m in models.items()}
            loops = {}
            for n, m in models.items():
                timed(m, inputs[n], 3)
                loops[n] = max(1, int(np.ceil(0.002 / min(timed(m, inputs[n], 3) for _ in range(5)))))
            samples = {n: [] for n in models}
            for _ in range(30):
                for n, m in models.items():
                    samples[n].append(timed(m, inputs[n], loops[n]))
            row = {"size": size, "batch": batch, "zero_fraction": zero, "seed": seed,
                   "nonzero": int(np.count_nonzero(w)),
                   "weight_bytes": {n: m.bytes for n, m in models.items()}, "microseconds": {}, "loops": loops}
            for n, s in samples.items():
                row["microseconds"][n] = [round(q * 1e6, 3) for q in statistics.quantiles(s, n=4)]
            rows.append(row)
    return rows


def verdict(ratios):
    if max(ratios) < 0.95:
        return "faster"
    return "slower" if min(ratios) > 1.05 else "inconclusive"


def summarise(rows):
    cells = []
    keys = ("size", "batch", "zero_fraction")
    for key, group in itertools.groupby(rows, key=lambda r: tuple(r[k] for k in keys)):
        group = list(group)
        cell = dict(zip(keys, key))
        medians = {n: [r["microseconds"][n][1] for r in group] for n in IMPLEMENTATIONS}
        cell["median_microseconds"] = {n: statistics.median(v) for n, v in medians.items()}
        cell["median_weight_bytes"] = {n: statistics.median(r["weight_bytes"][n] for r in group)
                                       for n in IMPLEMENTATIONS}
        for n, base in (("torch_events", "dense_float"), ("compiled", "dense_float"),
                        ("compiled_mul", "dense_float"), ("compiled", "compiled_mul")):
            ratios = [a / b for a, b in zip(medians[n], medians[base])]
            cell[f"{n}/{base}"] = {"median": round(statistics.median(ratios), 3), "min": round(min(ratios), 3),
                                   "max": round(max(ratios), 3), "verdict": verdict(ratios)}
        cells.append(cell)
    return cells


def conclude(exact, ops, cells):
    mismatches = sum(v for g in exact["groups"].values() for k, v in g.items() if k.startswith("mismatches"))
    controls = ops["dense_float"]["multiplications"] and ops["compiled_mul"]["vector_multiplications"]
    clean = not (ops["torch_events"]["multiplications"] or ops["compiled"]["vector_multiplications"])
    primary = [c[f"{n}/dense_float"]["verdict"] for c in cells for n in ("torch_events", "compiled")
               if c["size"] == 1024 and c["zero_fraction"] == 1 / 3]
    h3 = ("supported" if set(primary) == {"slower"} else
          "not supported" if "faster" in primary else "inconclusive")
    return {"H1": "supported" if mismatches == 0 and exact["count_errors"] == 0 else "not supported",
            "H2": "inconclusive" if not controls else "supported" if clean else "not supported", "H3": h3}


def save(name, value):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(value, indent=1) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    started = time.time()
    exact = exactness()
    ops = operators()
    rows = runtime()
    cells = summarise(rows)
    cpu = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "unknown")
    save("exactness.json", exact)
    save("operators.json", ops)
    save("runtime.json", rows)
    save("summary.json", {
        "verdicts": conclude(exact, ops, cells), "cells": cells,
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                        "numba": numba.__version__, "cpu": cpu, "numba_target": numba.core.config.CPU_NAME or
                        __import__("llvmlite.binding").binding.get_host_cpu_name(),
                        "torch_threads": torch.get_num_threads(), "blas": torch.backends.mkl.is_available() and "MKL"},
        "command": "python " + " ".join(sys.argv), "seconds": round(time.time() - started)})
    print(json.dumps(conclude(exact, ops, cells)))
