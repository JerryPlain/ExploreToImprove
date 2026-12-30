"""Look into failed episodes: until when could each still be saved, and does the same rescue work again?"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .attempts import go_on


@dataclass
class Rescues:
    """What came out of going back to every moment of some failed episodes and trying again from there."""

    success: np.ndarray  # (episodes, moments, tries)
    plan: np.ndarray  # (episodes, moments, chunk, numbers of an action): how the first successful try began, or nan

    @property
    def chance(self) -> np.ndarray:
        """The share of tries from every moment that succeed, (episodes, moments)."""
        return self.success.mean(axis=2)

    def last_way_out(self, least: float = 0.2) -> np.ndarray:
        """The last moment of each episode from which at least this share of the tries succeeds, or -1."""
        open_ = self.chance >= least
        return np.where(open_.any(axis=1), open_.shape[1] - 1 - open_[:, ::-1].argmax(axis=1), -1)


def point_of_no_return(worked: np.ndarray, least: int) -> np.ndarray:
    """The first moment of each episode from which on fewer than ``least`` tries work, up to its end.

    ``worked`` (episodes, moments) says how many tries worked from each moment. The answer is 0 if the episode was lost
    from the start, and the number of moments if it could be saved until its end.
    """
    open_ = worked >= least
    return np.where(open_.any(axis=1), open_.shape[1] - open_[:, ::-1].argmax(axis=1), 0)


def look_back(world, policy, paths: np.ndarray, tries: int, seed: int) -> Rescues:
    """Go back to every moment of these episodes and let the policy go on from there, with new random numbers."""
    chunks, rng = world.steps // world.chunk, np.random.default_rng(seed)
    success, plan = np.zeros((len(paths), chunks, tries), bool), []
    for moment in range(chunks):
        states = np.repeat(paths[:, moment * world.chunk], tries, axis=0)
        first = policy.plan(world.observe(states), rng.standard_normal((len(states), policy.size)))
        _, done = go_on(world, policy, states, moment, rng, first)
        success[:, moment] = done.reshape(len(paths), tries)
        winner = first[np.arange(len(paths)) * tries + success[:, moment].argmax(axis=1)]
        plan.append(np.where(success[:, moment].any(axis=1)[:, None, None], winner, np.nan))
    return Rescues(success, np.stack(plan, axis=1))


def nearest_elsewhere(policy, seen: np.ndarray, episodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For every moment the most similar one of another episode, and how far away it is for the policy.

    ``seen`` (n, features) is what the policy sees at the moments, ``episodes`` (n,) says where they come from.
    """
    looks = (seen - policy.seen[0]) / policy.seen[1]
    away = np.linalg.norm(looks[:, None] - looks[None], axis=2) / np.sqrt(looks.shape[1])
    away[episodes[:, None] == episodes[None]] = np.inf
    return away.argmin(axis=1), away.min(axis=1)
