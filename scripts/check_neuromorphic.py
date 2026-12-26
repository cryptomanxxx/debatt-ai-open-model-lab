"""Check the CPU stack in requirements-neuromorphic.txt. This is a toolchain check, not an experiment."""

import tempfile
from pathlib import Path

import nir
import snntorch as snn
import torch
from neurobench.benchmarks import Benchmark  # noqa: F401  (import check)
from sklearn.datasets import load_digits
from snntorch.export_nir import export_to_nir


def leaky(size, beta=0.9, **options):
    # One value per neuron: the NIR export fails when beta and threshold are plain numbers.
    return snn.Leaky(beta=torch.full((size,), beta), threshold=torch.ones(size), **options)


def check_neuron_against_plain_python():
    beta, current = 0.9, 0.3
    neuron = leaky(1, beta)
    state, spikes = neuron.init_leaky(), []
    membrane, spike, expected = 0.0, 0, []
    for _ in range(50):
        output, state = neuron(torch.tensor([current]), state)
        spikes.append(int(output))
        membrane = beta * membrane + current - spike
        spike = int(membrane > 1)
        expected.append(spike)
    assert sum(expected) > 0 and spikes == expected


def check_nir_round_trip():
    network = torch.nn.Sequential(torch.nn.Linear(4, 8), leaky(8, init_hidden=True))
    # The sample input has no batch dimension.
    graph = export_to_nir(network, torch.randn(4))
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "graph.nir"
        nir.write(path, graph)
        restored = nir.read(path)
    assert set(restored.nodes) == set(graph.nodes)
    assert torch.equal(torch.tensor(restored.nodes["0"].weight), network[0].weight.detach())


def check_offline_dataset():
    assert load_digits().data.shape == (1797, 64)


if __name__ == "__main__":
    torch.manual_seed(0)
    check_neuron_against_plain_python()
    check_nir_round_trip()
    check_offline_dataset()
    print(f"ok: torch {torch.__version__}, snntorch {snn.__version__}")
