"""Several rounds of self-improvement on RoboMimic's Square, on a CPU.

    python scripts/practise_rounds.py low_dim_v141.hdf5 --seed 1 --rounds 3 --workers 12    # one to two hours

The first policy is trained on 30 demonstrations. Every round then has four steps:

1. The policy tries the task once in each of 300 new scenes.
2. It retries every failure, up to ten times. In these retries it explores in every other plan (see explore.py).
3. The retries that worked are added to the training data.
4. A new policy is trained from scratch on all episodes collected so far.

The policy is tested before the first round and after every round, with two attempts in each of the 300 test scenes of
improve_square.py. It never practises in these scenes. In the first 24 of them it makes ten more attempts, which are
shown on the demo page. This is one example run. The demo page and the README quote the rounds of the large experiment.

If improve_square.py was run with --keep before, its first policy is used and need not be trained again.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from improve_square import DEMONSTRATIONS, EPOCHS, FIRST, RESULTS, SCENES, people, poses
from practise_exploring import AGAIN, retry

PRACTISED = 300  # new scenes in every round
SHOWN, TRIES = 24, 10  # test scenes on the demo page, and attempts in each


def practise(seed: int, file: str, rounds: int, workers: int) -> dict:
    import torch

    from explore_to_improve.attempts import go_on
    from explore_to_improve.explore import learn_to_explore
    from explore_to_improve.policy import train
    from explore_to_improve.square import SquareWorld

    torch.set_num_threads(workers)  # it learns while the simulation waits
    began, world = time.time(), SquareWorld(workers)
    order = np.random.default_rng([1, seed]).permutation(DEMONSTRATIONS)
    episodes = people(world, file, order[:FIRST])
    tests = world.scenes(1_000_000 * (seed + 1), SCENES)
    saved = RESULTS / f"seed_{seed}.pt"
    known = torch.load(saved, weights_only=False) if saved.exists() else {}
    policy = known.get("before") or train(world, episodes, seed, EPOCHS)
    out: dict = {"seed": seed, "demonstrations": FIRST, "practised": PRACTISED, "rounds": []}
    shown: dict = {}

    for number in range(rounds + 1):
        about: dict = {}
        if number:
            explorer = known.get("exploring") if number == 1 else None
            explorer = explorer or learn_to_explore(world, policy, episodes, seed, EPOCHS)
            starts = world.scenes(1_000_000 * (seed + 1) + 1000 * number, PRACTISED)
            rng = np.random.default_rng([9, seed, number])
            _, solved = go_on(world, policy, starts, 0, rng)
            rescued, used = retry(world, explorer, starts[~solved], rng)
            episodes += list(rescued.values())
            policy = train(world, episodes, seed, EPOCHS)
            about = {"failed": int((~solved).sum()), "tries": used.tolist()}  # the retry that worked, or 0
        _, done = go_on(world, policy, np.repeat(tests, AGAIN, axis=0), 0, np.random.default_rng([8, seed]))
        paths, won = go_on(world, policy, np.repeat(tests[:SHOWN], TRIES, axis=0), 0, np.random.default_rng([6, seed]))
        shown |= {f"paths_{number}": poses(paths), f"solved_{number}": won.reshape(SHOWN, TRIES)}
        about |= {"episodes": len(episodes), "solved": done.reshape(-1, AGAIN).sum(axis=1).tolist()}
        out["rounds"].append(about | {"minutes": round((time.time() - began) / 60, 1)})
        (RESULTS / f"rounds_{seed}.json").write_text(json.dumps(out))
        np.savez_compressed(RESULTS / f"rounds_{seed}.npz", **shown)
        rescues = (
            f", {sum(n > 0 for n in about['tries'])} of {about['failed']} failures solved in a retry" if number else ""
        )
        print(
            f"round {number}: {len(episodes)} episodes{rescues}; success in new scenes {100 * done.mean():.1f} %, "
            f"in the shown ones {100 * won.mean():.1f} % ({out['rounds'][-1]['minutes']} minutes)",
            flush=True,
        )
    world.close()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", help="low_dim_v141.hdf5, the 200 demonstrations of one person")
    parser.add_argument("--seed", type=int, default=0, help="other demonstrations, scenes and trainings")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4, help="processor cores")
    options = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    practise(options.seed, options.file, options.rounds, options.workers)


if __name__ == "__main__":
    main()
