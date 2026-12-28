"""SNN-001: models, operation counts, training. See README.md for the plan."""

import numpy as np
import snntorch as snn
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import StratifiedKFold, train_test_split
from snntorch import surrogate
from torch import nn
from torch.nn import functional as F

ROWS, PIXELS, CLASSES = 8, 8, 10
EPOCHS, BATCH = 60, 64
FOLDS, SEEDS, TUNING_SEED = 5, (0, 1, 2, 3, 4), 100
LEARNING_RATES, PENALTIES = (0.001, 0.005), (0.0, 0.1, 1.0)
NETWORKS = ("mlp", "gru", "snn_k1", "snn_k2", "snn_k4")


class MLP(nn.Module):
    def __init__(self, hidden=104):
        super().__init__()
        self.hidden = hidden
        self.first = nn.Linear(ROWS * PIXELS, hidden)
        self.second = nn.Linear(hidden, hidden)
        self.readout = nn.Linear(hidden, CLASSES)

    def forward(self, x):
        """Return logits, mean activation, and synaptic operations per image."""
        a = F.relu(self.first(x))
        b = F.relu(self.second(a))
        operations = ((x != 0).sum(1) + (a != 0).sum(1)) * self.hidden + (b != 0).sum(1) * CLASSES
        return self.readout(b), (a.mean() + b.mean()) / 2, operations

    def dense_macs(self):
        return (ROWS * PIXELS + self.hidden + CLASSES) * self.hidden


class GRU(nn.Module):
    def __init__(self, hidden=73):
        super().__init__()
        self.hidden = hidden
        self.gru = nn.GRU(PIXELS, hidden, batch_first=True)
        self.readout = nn.Linear(hidden, CLASSES)

    def forward(self, x):
        states, _ = self.gru(x.view(-1, ROWS, PIXELS))
        h = self.hidden
        # The initial state is zero, so the first step has no recurrent products.
        operations = (x != 0).sum(1) * 3 * h + (ROWS - 1) * 3 * h * h + CLASSES * h
        return self.readout(states[:, -1]), x.new_zeros(()), operations

    def dense_macs(self):
        return ROWS * 3 * self.hidden * (PIXELS + self.hidden) + CLASSES * self.hidden


class SNN(nn.Module):
    def __init__(self, hold, hidden=128):
        super().__init__()
        self.hold, self.hidden = hold, hidden
        self.input = nn.Linear(PIXELS, hidden)
        self.recurrent = nn.Linear(hidden, hidden, bias=False)
        self.readout = nn.Linear(hidden, CLASSES)
        self.neuron = snn.Leaky(beta=0.9, learn_beta=True, spike_grad=surrogate.atan())

    def forward(self, x):
        rows = x.view(-1, ROWS, PIXELS)
        spikes = x.new_zeros(len(x), self.hidden)
        membrane = self.neuron.init_leaky()
        total = torch.zeros_like(spikes)
        for row in range(ROWS):
            current = self.input(rows[:, row])
            for _ in range(self.hold):
                spikes, membrane = self.neuron(current + self.recurrent(spikes), membrane)
                total = total + spikes
        steps = ROWS * self.hold
        # Summing the readout over time equals reading out the spike counts.
        logits = self.readout(total / steps)
        count, last = total.detach().sum(1), spikes.detach().sum(1)
        operations = (x != 0).sum(1) * self.hidden + (count - last) * self.hidden + count * CLASSES
        return logits, total.mean() / steps, operations.round().long()

    def dense_macs(self):
        """Every time step evaluated densely, as a clock-driven simulator does."""
        return ROWS * self.hold * self.hidden * (PIXELS + self.hidden + CLASSES)

    def neuron_updates(self):
        return ROWS * self.hold * self.hidden


def build(name):
    if name.startswith("snn_k"):
        return SNN(int(name[5:]))
    return {"mlp": MLP, "gru": GRU}[name]()


def load():
    data = load_digits()
    return (data.data / 16).astype(np.float32), data.target.astype(np.int64)


def split(labels, fold):
    folds = StratifiedKFold(FOLDS, shuffle=True, random_state=0).split(labels, labels)
    rest, test = list(folds)[fold]
    train, validation = train_test_split(rest, test_size=0.2, random_state=0, stratify=labels[rest])
    return train, validation, test


def train(name, x, y, rate, penalty, seed, epochs=EPOCHS):
    torch.manual_seed(seed)
    model = build(name)
    optimizer = torch.optim.Adam(model.parameters(), lr=rate)
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    for _ in range(epochs):
        for batch in torch.randperm(len(x)).split(BATCH):
            logits, activity, _ = model(x[batch])
            loss = F.cross_entropy(logits, y[batch]) + penalty * activity
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()


@torch.no_grad()
def evaluate(model, x):
    logits, activity, operations = model(torch.from_numpy(x))
    return logits.argmax(1).numpy(), operations.numpy(), float(activity)


def grid(name):
    penalties = (0.0,) if name == "gru" else PENALTIES
    return [(rate, penalty) for rate in LEARNING_RATES for penalty in penalties]


def choose(trials):
    """Fewest operations within 1 point of the best accuracy; then accuracy; then grid order."""
    best = max(t["accuracy"] for t in trials)
    near = [t for t in trials if t["accuracy"] >= best - 0.01 - 1e-12]
    return min(near, key=lambda t: (t["operations"], -t["accuracy"]))
