"""Does a rescue transfer to another failure? The parts that do not touch the simulator.

At a point (failure, t) the most alike point of *another* failure is found, and that point's most
reliable rescue is borrowed: the one whose latent noise eps succeeded most often when it was used
again ("same_eps" of scripts/repeat_rescues.py; ties: the smaller attempt number). The borrowed eps is
applied here and compared with a freshly drawn perturbation at the same point ("fresh" there).

How alike two points are is the distance of their fingerprints. The fingerprint is SOE's mu and sigma,
at distance sqrt(|d mu|^2 + alpha^2 |d sigma|^2): the expected change of z = mu + alpha * sigma * eps
under the same eps. The study counts two points as alike below 1.480, the median change of the
fingerprint within 5 steps of the same episode (scripts/describe_rescues.py), fixed before any rescue
was borrowed. The policy's observation features (Euclidean distance) are a second fingerprint.
"""

import numpy as np
import pandas as pd

POINT = ["split", "index", "t"]


def ms_distance(mu_a, sigma_a, mu_b, sigma_b, alpha):
    """Distance between mu-sigma fingerprints (last axis), broadcasting over the leading axes."""
    return np.sqrt(((mu_a - mu_b) ** 2).sum(-1) + alpha**2 * ((sigma_a - sigma_b) ** 2).sum(-1))


def nearest_other(index, dist):
    """For every point, the nearest point of another failure: ``index`` is the failure of each point,
    ``dist`` the matrix of distances between points. Returns (position of the neighbour, distance)."""
    d = np.array(dist, dtype=float)
    d[np.asarray(index)[:, None] == np.asarray(index)[None, :]] = np.inf
    j = d.argmin(axis=1)
    return j, d[np.arange(len(d)), j]


def most_reliable(retest_attempts):
    """Per point, its most reliable stored chunk: most "same_eps" successes, ties to the smaller attempt
    number. Returns a frame with the point, ``stored_k`` and its successes."""
    reuse = retest_attempts[retest_attempts.arm == "same_eps"]
    counts = reuse.groupby(POINT + ["stored_k"]).success.sum().rename("reuse_successes").reset_index()
    counts = counts.sort_values(POINT + ["reuse_successes", "stored_k"], ascending=[True] * 3 + [False, True])
    return counts.groupby(POINT).head(1).reset_index(drop=True)


def table_of(rows):
    return pd.DataFrame(rows).sort_values(["index", "t", "arm", "r"]).reset_index(drop=True)
