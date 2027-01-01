"""Dense and add/subtract/skip implementations of Y = W X for ternary W (m x n) and 8-bit X (n x B)."""
import numba
import numpy as np
import torch

LARGEST_INPUT = 128


def max_inputs(accumulator):
    """Largest n for which no partial sum of n signed 8-bit inputs can overflow (or round, for float32)."""
    limit = 2**24 if accumulator == "float32" else np.iinfo(accumulator).max
    return limit // LARGEST_INPUT


def check(weights, x=None, accumulator="int32"):
    if weights.ndim != 2 or not np.isin(weights, (-1, 0, 1)).all():
        raise ValueError("weights must be a matrix of -1, 0 and 1")
    if weights.shape[1] > max_inputs(accumulator):
        raise ValueError(f"too many inputs for an exact {accumulator} result")
    if x is not None and (x.dtype != np.int8 or x.ndim != 2 or x.shape[0] != weights.shape[1]):
        raise ValueError("inputs must be an int8 matrix with one row per weight column")


def random_weights(shape, zero_fraction, rng):
    p = (1 - zero_fraction) / 2
    return rng.choice(np.array([-1, 0, 1], np.int8), size=shape, p=[p, zero_fraction, p])


def random_inputs(shape, rng):
    return rng.integers(-128, 128, size=shape, dtype=np.int8)


def reference(weights, x):
    return weights.astype(np.int64) @ x.astype(np.int64)


class DenseFloat:
    def __init__(self, weights):
        check(weights, accumulator="float32")
        self.w = torch.from_numpy(weights.astype(np.float32))
        self.bytes = self.w.nbytes

    def prepare(self, x):
        return torch.from_numpy(x.astype(np.float32))

    def __call__(self, x):
        return torch.mm(self.w, x)


class TorchEvents:
    def __init__(self, weights):
        check(weights)
        self.m = weights.shape[0]
        self.plus = [torch.from_numpy(i.astype(np.int32)) for i in np.nonzero(weights == 1)]
        self.minus = [torch.from_numpy(i.astype(np.int32)) for i in np.nonzero(weights == -1)]
        self.bytes = sum(t.nbytes for t in self.plus + self.minus)

    def prepare(self, x):
        return torch.from_numpy(x.astype(np.int32))

    def total(self, x, events):
        rows, columns = events
        return torch.zeros(self.m, x.shape[1], dtype=torch.int32).index_add_(0, rows, x.index_select(0, columns))

    def __call__(self, x):
        return self.total(x, self.plus).sub_(self.total(x, self.minus))


@numba.njit
def add_subtract(x, columns, middle, ends, out):
    """Row i adds inputs columns[ends[i]:middle[i]] and subtracts columns[middle[i]:ends[i + 1]]."""
    batch = x.shape[1]
    for i in range(out.shape[0]):
        if batch == 1:  # one vector: sum in a register
            total = np.int32(0)
            for k in range(ends[i], middle[i]):
                total += x[columns[k], 0]
            for k in range(middle[i], ends[i + 1]):
                total -= x[columns[k], 0]
            out[i, 0] = total
            continue
        row = out[i]
        row[:] = 0
        for k in range(ends[i], middle[i]):
            source = x[columns[k]]
            for b in range(batch):
                row[b] += source[b]
        for k in range(middle[i], ends[i + 1]):
            source = x[columns[k]]
            for b in range(batch):
                row[b] -= source[b]


@numba.njit
def multiply_add(x, columns, values, ends, out):
    """The same sparse traversal, multiplying by the stored weight."""
    batch = x.shape[1]
    for i in range(out.shape[0]):
        if batch == 1:
            total = np.int32(0)
            for k in range(ends[i], ends[i + 1]):
                total += values[k] * x[columns[k], 0]
            out[i, 0] = total
            continue
        row = out[i]
        row[:] = 0
        for k in range(ends[i], ends[i + 1]):
            source = x[columns[k]]
            value = values[k]
            for b in range(batch):
                row[b] += value * source[b]


class Compiled:
    def __init__(self, weights):
        check(weights)
        self.m = weights.shape[0]
        # Within each row: +1 columns first, then -1 columns.
        groups = [(np.flatnonzero(row == 1), np.flatnonzero(row == -1)) for row in weights]
        self.columns = np.concatenate([c for g in groups for c in g]).astype(np.int32)
        self.ends = np.concatenate([[0], np.cumsum([len(p) + len(q) for p, q in groups])]).astype(np.int32)
        self.middle = (self.ends[:-1] + [len(p) for p, _ in groups]).astype(np.int32)
        self.bytes = self.columns.nbytes + self.ends.nbytes + self.middle.nbytes

    def prepare(self, x):
        return x.astype(np.int32)

    def __call__(self, x):
        out = np.empty((self.m, x.shape[1]), np.int32)
        add_subtract(x, self.columns, self.middle, self.ends, out)
        return out


class CompiledMul(Compiled):
    def __init__(self, weights):
        super().__init__(weights)
        self.values = np.ones(len(self.columns), np.int32)
        for start, stop in zip(self.middle, self.ends[1:]):
            self.values[start:stop] = -1
        self.bytes = self.columns.nbytes + self.ends.nbytes + self.values.nbytes

    def __call__(self, x):
        out = np.empty((self.m, x.shape[1]), np.int32)
        multiply_add(x, self.columns, self.values, self.ends, out)
        return out


IMPLEMENTATIONS = {
    "dense_float": DenseFloat,
    "torch_events": TorchEvents,
    "compiled": Compiled,
    "compiled_mul": CompiledMul,
}


def evaluate(name, weights, x):
    check(weights, x)
    model = IMPLEMENTATIONS[name](weights)
    return np.asarray(model(model.prepare(x)))
