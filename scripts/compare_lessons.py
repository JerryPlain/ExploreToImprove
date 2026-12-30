"""What is different about a rescue and a demonstration of the same scene? Four numbers for every new episode of round 1.

    python scripts/compare_lessons.py --jobs 10      # the ten seeds of the README: two minutes on ten cores

A description made after the runs, not one of the questions with a rule. It practises one round like nut_study.py, looks
at the episodes of all four ways, and writes docs/data/lessons.json.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from failforward.attempts import go_on
from failforward.demonstrator import demonstrate
from failforward.nut import OPEN, NutWorld, turn
from failforward.policy import train
from failforward.practice import try_again
from failforward.stats import over_seeds
from nut_study import PRACTICE, TRIES, WAYS, demonstrations, practice_scenes

FILE = Path(__file__).resolve().parents[1] / "docs/data/lessons.json"
TILTED = 15  # degrees: more than the play around the peg allows


def describe(world: NutWorld, path: np.ndarray) -> dict[str, float]:
    """One successful episode, up to the moment at which it is solved."""
    path = path[: world.solved(path).argmax() + 1]
    closed = path[:, 5] < 0.7 * OPEN
    upright = np.clip(turn(path[:, 10:14])[:, 2, 2], -1, 1)
    return {
        "actions": len(path) - 1,
        "way": 100 * np.linalg.norm(np.diff(path[:, 1:4], axis=0), axis=1).sum(),
        "grasped_again": (np.diff(closed.astype(int)) == 1).sum() > 1,
        "tilted": np.degrees(np.arccos(upright)).max() > TILTED,
    }


def lessons(seed: int) -> dict[str, dict[str, float]]:
    """The averages of the new episodes of round 1, for each of the four ways."""
    torch.set_num_threads(1)
    world, rng = NutWorld(1), np.random.default_rng([seed, 1])
    policy = train(world, demonstrations(world, seed), seed)
    states = practice_scenes(world, seed, 1, PRACTICE)
    paths, done = go_on(world, policy, states, 0, rng)
    failed = np.flatnonzero(~done)
    rescued, _ = try_again(world, policy, states[failed], TRIES, rng)
    keys = sorted(rescued)
    solved = rng.permutation(np.flatnonzero(done))[: len(rescued)]
    episodes = {"own_failed": [rescued[key] for key in keys], "own_solved": list(paths[solved])}
    for way, scenes in (("shown_failed", failed[keys]), ("shown_solved", solved)):
        shown = demonstrate(world, states[scenes], 1_000 + seed)
        episodes[way] = list(shown[world.solved(shown).any(axis=1)])
    told = {way: [describe(world, path) for path in episodes[way]] for way in WAYS}
    return {way: {"episodes": len(rows)} | {key: float(np.mean([row[key] for row in rows])) for key in rows[0]} for way, rows in told.items()}  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=1)
    chosen = parser.parse_args()
    seeds = range(10, 20)
    with ProcessPoolExecutor(chosen.jobs, multiprocessing.get_context("spawn")) as pool:
        found = list(pool.map(lessons, seeds))
    told: dict = {}
    for way in WAYS:
        told[way] = {"episodes": sum(one[way]["episodes"] for one in found)}
        for key, times in (("grasped_again", 100), ("tilted", 100), ("actions", 1), ("way", 1)):
            value = over_seeds([times * one[way][key] for one in found])
            told[way][key] = dict(zip(("value", "low", "high"), (round(x, 1) for x in value)))
        row = told[way]
        print(
            f"{way:<13} {row['episodes']:>4} episodes, a second grasp in {row['grasped_again']['value']:.1f} %, "
            f"nut tilted by more than {TILTED} degrees in {row['tilted']['value']:.1f} %, "
            f"{row['actions']['value']:.1f} actions, {row['way']['value']:.0f} cm"
        )
    FILE.write_text(json.dumps(told, indent=1) + "\n")


if __name__ == "__main__":
    main()
