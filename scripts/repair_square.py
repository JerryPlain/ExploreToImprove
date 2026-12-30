"""Find the second in which a failure was decided, and change only that second. RoboMimic's Square, on a CPU.

    python scripts/improve_square.py low_dim_v141.hdf5 --seeds 0-1 --keep    # first: it saves the policies
    python scripts/repair_square.py --seeds 0-1 --workers 14

The first policy tries the first 60 test scenes once. The simulator saves its complete state at every step, so each
failed attempt can be put back to any of its 20 seconds. For every second:

1. The policy goes on from there by itself, ten times with new random numbers.
2. The robot goes on from there ten times more. Now it explores for one second, and the policy does the rest by itself.

The *point of no return* is the first second from which on at most one of the ten tries in step 1 works, up to the end
of the attempt. Before it, the attempt could still succeed. By then, the mistake has been made.

The demo page and the overview figure show failures from this script. They are examples to look at. The numbers in the
README come from the large experiments, where the failures of two tasks were examined in the same way with new tries for
each comparison (study/README.md).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time

import numpy as np

from explore_to_improve.rescue import point_of_no_return
from improve_square import RESULTS, numbers, poses

SCENES, TRIES, SECONDS = 60, 10, 20
STEPS, PLANS = 20, 2  # in one second
LEAST = 2  # so many of ten tries have to work, else the attempt counts as lost


def go_back(world, policies: dict, paths: np.ndarray, scenes, second: int, seed: int) -> dict:
    """Ten tries from this second of each attempt by the policy alone, and ten in which one second is changed.

    The random numbers depend only on the scene and the second, so one failure can be simulated again without the others.
    """
    from explore_to_improve.attempts import go_on
    from explore_to_improve.explore import Briefly

    ways, out = {"alone": policies["before"], "changed": Briefly(policies["exploring"], PLANS)}, {}
    states, chunks = np.repeat(paths[:, STEPS * second], TRIES, axis=0), world.steps // world.chunk
    for number, (way, policy) in enumerate(ways.items()):
        of_each = (np.random.default_rng([8, seed, scene, second, number]) for scene in scenes)
        noise = np.concatenate([rng.standard_normal((TRIES, chunks, policy.size)) for rng in of_each])
        tried, solved = go_on(world, policy, states, PLANS * second, noise)
        out[way] = tried.reshape(len(paths), TRIES, *tried.shape[1:]), solved.reshape(len(paths), TRIES)
    return out


def first_attempts(world, policy, scenes: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """One attempt in each scene, and which of them failed."""
    from explore_to_improve.attempts import go_on

    paths, solved = go_on(world, policy, scenes, 0, np.random.default_rng([3, seed]))
    return paths, np.flatnonzero(~solved)


def examine(seed: int, workers: int) -> None:
    import torch

    from explore_to_improve.square import SquareWorld

    torch.set_num_threads(2)
    began, world = time.time(), SquareWorld(workers)
    policies = torch.load(RESULTS / f"seed_{seed}.pt", weights_only=False)
    scenes = np.load(RESULTS / f"seed_{seed}.npz")["scenes"][:SCENES]
    paths, failed = first_attempts(world, policies["before"], scenes, seed)
    worked = {way: np.zeros((len(failed), SECONDS), int) for way in ("alone", "changed")}
    for second in range(SECONDS):
        for way, (_, solved) in go_back(world, policies, paths[failed], failed, second, seed).items():
            worked[way][:, second] = solved.sum(axis=1)
    world.close()
    lost = point_of_no_return(worked["alone"], LEAST)
    result = {"seed": seed, "scenes": SCENES, "tries": TRIES, "failed": failed.tolist(), "lost": lost.tolist()}
    result |= {way: counts.tolist() for way, counts in worked.items()} | {"minutes": round((time.time() - began) / 60)}
    (RESULTS / f"repair_{seed}.json").write_text(json.dumps(result))
    np.savez_compressed(RESULTS / f"repair_{seed}.npz", states=paths[failed][:, ::STEPS], first=poses(paths[failed]))
    middle = (lost > 0) & (lost < SECONDS)
    print(
        f"seed {seed}: {len(failed)} failures, {middle.sum()} of them decided on the way, {result['minutes']} minutes"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=numbers, default=[0], help="one, or from-to")
    parser.add_argument("--workers", type=int, default=4, help="processor cores for each repetition")
    options = parser.parse_args()
    running = [
        multiprocessing.get_context("spawn").Process(target=examine, args=(seed, options.workers))
        for seed in options.seeds
    ]
    for process in running:
        process.start()
    for process in running:
        process.join()


if __name__ == "__main__":
    main()
