import pytest

pytest.importorskip("torch")
pytest.importorskip("numba")

import numpy as np

from mmf001 import IMPLEMENTATIONS, check, evaluate, max_inputs, random_inputs, random_weights, reference
from mmf001_scalar import ternary_product


@pytest.mark.parametrize("name", IMPLEMENTATIONS)
@pytest.mark.parametrize("batch", [1, 5, 64])
@pytest.mark.parametrize("zero", [0, 0.5, 1])
def test_matches_reference_and_scalar(name, batch, zero):
    rng = np.random.default_rng(7)
    w, x = random_weights((9, 33), zero, rng), random_inputs((33, batch), rng)
    result = evaluate(name, w, x)
    assert (result == reference(w, x)).all()
    assert result[:, 0].tolist() == ternary_product(w.tolist(), x[:, 0].tolist())[0]


def test_bounds_are_tight():
    assert (max_inputs("int16"), max_inputs("int32"), max_inputs("float32")) == (255, 16_777_215, 131_072)
    worst = np.full(256, 128, np.int16)  # -1 times -128, 256 times
    assert worst[:255].sum(dtype=np.int16) == 255 * 128
    assert worst.sum(dtype=np.int16) != 256 * 128
    check(np.zeros((1, 255), np.int8), accumulator="int16")
    with pytest.raises(ValueError):
        check(np.zeros((1, 256), np.int8), accumulator="int16")


@pytest.mark.parametrize("w, x", [
    (np.array([[2, 0]], np.int8), np.zeros((2, 1), np.int8)),
    (np.array([[1, 0]], np.int8), np.zeros((3, 1), np.int8)),
    (np.array([[1, 0]], np.int8), np.zeros((2, 1), np.int32)),
])
def test_rejects_bad_input(w, x):
    with pytest.raises(ValueError):
        evaluate("compiled", w, x)
