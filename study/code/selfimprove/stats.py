"""The interval used in the result tables."""

import numpy as np


def wilson(k, n, z=1.96):
    """95 % Wilson interval of a success rate k / n (stays inside [0, 1], fine for small n)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (float(centre - half), float(centre + half))
