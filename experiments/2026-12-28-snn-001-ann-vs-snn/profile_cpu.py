"""Time inference on one CPU thread and list the executed operators. Writes results/profile.json.

Weights are untrained: these dense implementations do the same work whatever the weights or spikes are.
"""

import json
import platform
import resource
import time
from pathlib import Path

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

from snn001 import NETWORKS, build, load

MATRIX_PRODUCTS = ("aten::addmm", "aten::mm", "aten::matmul", "aten::bmm", "aten::gru", "aten::linear",
                   "aten::mkldnn_rnn_layer")


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    x = torch.from_numpy(load()[0])
    result = dict(cpu=platform.processor() or platform.machine(), networks={})
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            result["cpu"] = line.split(":")[1].strip()
            break
    for name in NETWORKS:
        torch.manual_seed(0)
        model = build(name).eval()
        entry = {}
        for batch, repeats in ((1, 500), (360, 100)):
            for _ in range(20):
                model(x[:batch])
            times = []
            for _ in range(repeats):
                start = time.perf_counter()
                model(x[:batch])
                times.append((time.perf_counter() - start) * 1000)
            entry[f"batch_{batch}_ms"] = dict(zip(("q25", "median", "q75"),
                                                  np.quantile(times, [0.25, 0.5, 0.75]).round(4).tolist()))
        with profile(activities=[ProfilerActivity.CPU]) as trace:
            model(x[:1])
        entry["operators"] = {e.key: e.count for e in trace.key_averages() if e.key in MATRIX_PRODUCTS}
        entry["parameter_bytes"] = sum(p.numel() * p.element_size() for p in model.parameters())
        result["networks"][name] = entry
    result["process_peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    (Path(__file__).parent / "results" / "profile.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
