import pytest

pytest.importorskip("torch")
pytest.importorskip("snntorch")

import numpy as np
import torch

import analyse
from snn001 import FOLDS, NETWORKS, SNN, MLP, build, choose, load, split


def event_driven(model, image):
    """The SNN in plain Python: touches a weight only for a nonzero pixel or a spike, and counts it."""
    w_in, bias = model.input.weight.tolist(), model.input.bias.tolist()
    w_rec = model.recurrent.weight.tolist()
    w_out, b_out = model.readout.weight.tolist(), model.readout.bias.tolist()
    n, steps, beta = model.hidden, 8 * model.hold, float(model.neuron.beta)
    membrane, spiked, logits, operations = [0.0] * n, [], [0.0] * 10, 0
    for step in range(steps):
        if step % model.hold == 0:
            row = image[step // model.hold * 8:][:8]
            current = list(bias)
            for j, pixel in enumerate(row):
                if pixel:
                    for i in range(n):
                        current[i] += w_in[i][j] * pixel
                        operations += 1
        total = list(current)
        for j in spiked:
            for i in range(n):
                total[i] += w_rec[i][j]
                operations += 1
        membrane = [beta * m + c - (m > 1) for m, c in zip(membrane, total)]
        spiked = [i for i, m in enumerate(membrane) if m > 1]
        for j in spiked:
            for i in range(10):
                logits[i] += w_out[i][j]
                operations += 1
    return [v / steps + b for v, b in zip(logits, b_out)], operations


@pytest.mark.parametrize("hold", [1, 2, 4])
def test_snn_matches_event_driven_reference(hold):
    torch.manual_seed(1)
    model = SNN(hold, hidden=16)
    with torch.no_grad():
        model.input.weight.mul_(3)
        x = torch.from_numpy(load()[0][:5])
        logits, activity, operations = model(x)
    assert 0 < activity < 1
    for i in range(5):
        expected, count = event_driven(model, x[i].tolist())
        assert logits[i].tolist() == pytest.approx(expected, abs=1e-4)
        assert int(operations[i]) == count


def test_mlp_operation_count():
    model = MLP(hidden=2)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.first.weight[0] = 1  # one active unit in the first layer, none in the second
        x = torch.zeros(1, 64)
        x[0, :3] = 1
        assert int(model(x)[2]) == 3 * 2 + 1 * 2
        model.first.bias.fill_(1)
        model.second.bias.fill_(1)
        assert int(model(torch.ones(1, 64))[2]) == model.dense_macs()


def test_parameter_counts_match_within_one_percent():
    counts = [sum(p.numel() for p in build(n).parameters()) for n in NETWORKS]
    assert max(counts) / min(counts) < 1.011


def test_splits_are_disjoint_and_cover_everything():
    _, y = load()
    tests = []
    for fold in range(FOLDS):
        parts = split(y, fold)
        assert sorted(np.concatenate(parts)) == list(range(len(y)))
        tests.extend(parts[2])
    assert sorted(tests) == list(range(len(y)))


def test_choose_prefers_fewer_operations_only_within_one_point():
    trials = [dict(accuracy=0.95, operations=9), dict(accuracy=0.945, operations=5), dict(accuracy=0.93, operations=1)]
    assert choose(trials)["operations"] == 5


def test_verdict_rule():
    def case(difference, ratio):
        return dict(difference_bounds=difference, ratio_bounds=ratio)

    good, slow = case([-0.01, 0.01], [0.5, 0.6]), case([-0.01, 0.01], [1.5, 1.6])
    worse, unclear = case([-0.09, -0.05], [0.5, 0.6]), case([-0.03, -0.01], [0.5, 0.6])
    assert analyse.verdict([good, slow]) == "supported"
    assert analyse.verdict([worse, slow]) == "not supported"
    assert analyse.verdict([unclear, slow]) == "inconclusive"


def test_spike_budget_is_the_break_even_point():
    budget = analyse.spike_budget(mlp_operations=5380, linear_operations=300)
    assert budget["input_operations"] == 30 * 128
    assert budget["input_operations"] + budget["spikes"] * 138 == pytest.approx(5380)
