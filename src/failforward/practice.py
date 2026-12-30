"""Practise on the failures: try a failed scene again until it works, keep that episode, and learn from it."""

from __future__ import annotations

import numpy as np

from .attempts import go_on

AFTER = 5  # an episode that is kept ends so many actions after its success


def cut(world, path: np.ndarray) -> np.ndarray:
    """A successful path up to a few actions after its success."""
    return path[: world.solved(path).argmax() + AFTER + 1]


def try_again(world, policy, states: np.ndarray, tries: int, rng: np.random.Generator) -> tuple[dict, np.ndarray]:
    """Try every scene until it succeeds, at most ``tries`` times.

    Returns the successful episodes, by the row of their scene, and for every scene the number of the try that
    succeeded, or 0.
    """
    kept, used = {}, np.zeros(len(states), int)
    for number in range(1, tries + 1):
        left = np.flatnonzero(used == 0)
        if not len(left):
            break
        paths, done = go_on(world, policy, states[left], 0, rng)
        used[left[done]] = number
        kept |= {int(scene): cut(world, path) for scene, path in zip(left[done], paths[done])}
    return kept, used


def spread(world, policy, states: np.ndarray, plans: int = 10, seed: int = 0) -> float:
    """How different the plans for the same moment are, in millimetres.

    It is the standard deviation of where the hand is sent, over so many plans, averaged over the actions and the
    directions: the median over the states.
    """
    seen = np.repeat(world.observe(states), plans, axis=0)
    noise = np.random.default_rng(seed).standard_normal((len(seen), policy.size))
    places = policy.plan(seen, noise)[..., :3].reshape(len(states), plans, -1)
    return float(1000 * np.median(places.std(axis=1).mean(axis=1)))
