import itertools

import pytest

from mmf001_scalar import ternary_product


def test_known_product_and_counts():
    result, counts = ternary_product([[1, -1, 0], [0, 0, 0], [-1, -1, 1]], [5, 7, -3])
    assert result == [-2, 0, -15]
    assert counts == {"additions": 2, "subtractions": 3, "skipped": 4}


def test_every_short_row_matches_multiplication():
    for row in itertools.product((-1, 0, 1), repeat=3):
        for x in itertools.product((-128, 0, 1, 127), repeat=3):
            assert ternary_product([row], x)[0] == [sum(w * v for w, v in zip(row, x))]


@pytest.mark.parametrize("weights", [[[2]], [[1, 0]], [[0.5]]])
def test_rejects_bad_weights(weights):
    with pytest.raises(ValueError):
        ternary_product(weights, [3])
