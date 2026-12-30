"""Which rescue is borrowed from which failure (selfimprove/transfer.py).

The borrowed rescue must come from another failure and be that point's most reliable stored chunk;
distances must come out as worked by hand.
"""

import numpy as np
import pandas as pd
from selfimprove import transfer as T


def test_ms_distance_is_the_expected_change_of_z():
    mu_a, s_a = np.zeros(2), np.ones(2)
    mu_b, s_b = np.array([3.0, 0.0]), np.array([1.0, 1.5])
    assert np.isclose(T.ms_distance(mu_a, s_a, mu_b, s_b, alpha=2.0), np.sqrt(9 + 4 * 0.25))


def test_nearest_other_never_borrows_from_the_same_failure():
    index = [1, 1, 2, 3]
    dist = np.array([[0, 0.1, 0.9, 0.5], [0.1, 0, 0.3, 0.8], [0.9, 0.3, 0, 0.7], [0.5, 0.8, 0.7, 0]])
    j, d = T.nearest_other(index, dist)
    assert j.tolist() == [3, 2, 1, 0] and np.allclose(d, [0.5, 0.3, 0.3, 0.5])


def test_most_reliable_takes_the_most_successes_then_the_smaller_attempt():
    rows = []
    for k, s in ((1, 3), (4, 6)):  # point (5, 40): chunk 4 succeeded more often
        rows += [
            {"split": "pool", "index": 5, "t": 40, "arm": "same_eps", "stored_k": k, "success": r < s} for r in range(8)
        ]
    for k in (2, 0):  # point (5, 80): a tie, the smaller attempt number
        rows += [
            {"split": "pool", "index": 5, "t": 80, "arm": "same_eps", "stored_k": k, "success": r < 5} for r in range(8)
        ]
    rows += [{"split": "pool", "index": 5, "t": 40, "arm": "replay", "stored_k": 1, "success": True} for _ in range(8)]
    best = T.most_reliable(pd.DataFrame(rows))
    assert best[["t", "stored_k", "reuse_successes"]].values.tolist() == [[40, 4, 6], [80, 0, 5]]
