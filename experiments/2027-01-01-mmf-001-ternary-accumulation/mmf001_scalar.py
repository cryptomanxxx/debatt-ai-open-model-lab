"""Ternary product in plain Python, counting every operation. Standard library only, so CI can test it."""


def ternary_product(weights, x):
    """Return W x and the operations used. Weights are rows of -1, 0, +1."""
    counts = {"additions": 0, "subtractions": 0, "skipped": 0}
    result = []
    for row in weights:
        if len(row) != len(x):
            raise ValueError("each weight row needs one weight per input")
        total = 0
        for w, value in zip(row, x):
            if w == 1:
                total += value
                counts["additions"] += 1
            elif w == -1:
                total -= value
                counts["subtractions"] += 1
            elif w == 0:
                counts["skipped"] += 1
            else:
                raise ValueError("weights must be -1, 0 or 1")
        result.append(total)
    return result, counts
