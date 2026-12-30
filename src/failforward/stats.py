"""Shares and differences with their 95 % intervals."""

from __future__ import annotations

import numpy as np


def wilson(successes: int, trials: int) -> tuple[float, float]:
    """The interval of a share from independent tries (Wilson, 1927)."""
    if not trials:
        return 0.0, 1.0
    z, share = 1.959964, successes / trials
    middle = share + z * z / (2 * trials)
    half = z * np.sqrt(share * (1 - share) / trials + z * z / (4 * trials * trials))
    return tuple(float(edge) for edge in (np.array([middle - half, middle + half]) / (1 + z * z / trials)))


def interval(values: np.ndarray, draws: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """The mean of one value per scene and its bootstrap interval.

    For the difference of two policies, give the differences scene by scene: then both are compared on the same scenes.
    """
    values = np.asarray(values, float)
    picked = np.random.default_rng(seed).integers(0, len(values), (draws, len(values)))
    low, high = np.quantile(values[picked].mean(axis=1), [0.025, 0.975])
    return float(values.mean()), float(low), float(high)


def over_seeds(values: np.ndarray) -> tuple[float, float, float]:
    """The mean of one value per training and its interval (Student's t): how much of it is the luck of training?"""
    values = np.asarray(values, float)
    z, free = 1.959964, len(values) - 1
    if not free:
        return float(values[0]), float("-inf"), float("inf")
    # the 97.5 % point of the t distribution, by its expansion around the normal one
    t = z + (z**3 + z) / (4 * free) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * free**2)
    t += (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * free**3)
    half = t * values.std(ddof=1) / np.sqrt(len(values))
    return float(values.mean()), float(values.mean() - half), float(values.mean() + half)
