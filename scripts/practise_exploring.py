"""Does a policy improve more if it explores in its retries? One more question to the policies of improve_square.py.

    python scripts/improve_square.py low_dim_v141.hdf5 --seeds 0-9 --jobs 4 --keep    # first, and with --keep
    python scripts/practise_exploring.py low_dim_v141.hdf5 --seeds 0-9 --jobs 4
    python scripts/practise_exploring.py --report                                     # the table from the saved results

There, the first policy has tried each of its failures again by itself, up to ten times, and a new policy has learned
from what worked ("own"). Here it tries the same failures again, as often, but explores in every other plan, beginning
with the first. What works joins the same 30 demonstrations, and a new policy learns from them, with the same seed and
as many epochs ("explored"). Both are tested in the 300 new scenes, two new tries in each, with the same random numbers.

The rule, written down before the runs: exploring makes the policy improve more if the whole 95 % interval of the
difference in success, "explored" minus "own", lies above zero over the ten repetitions (Student's t); less, if it lies
below; otherwise it stays open. Reported besides, without a rule: how many failures are rescued in each way, how the
solutions differ, and how many of the test scenes are solved in both and in none of the two tries.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time

import numpy as np

from explain_square import EverySecond
from explore_to_improve.stats import over_seeds
from improve_square import EPOCHS, FIRST, RESULTS, SCENES, TRIES, grasps, numbers, people

AGAIN = 2  # new tries in each test scene
POLICIES = ("own", "explored")


def retry(world, explorer, starts: np.ndarray, rng) -> tuple[dict, np.ndarray]:
    """Like practice.try_again, but exploring in every other plan: each try begins with an explored one."""
    from explore_to_improve.attempts import go_on
    from explore_to_improve.practice import cut

    kept, used = {}, np.zeros(len(starts), int)
    for number in range(1, TRIES + 1):
        left = np.flatnonzero(used == 0)
        if not len(left):
            break
        paths, done = go_on(world, EverySecond(explorer), starts[left], 0, rng)
        used[left[done]] = number
        kept |= {int(scene): cut(world, path) for scene, path in zip(left[done], paths[done])}
    return kept, used


def repetition(seed: int, file: str, workers: int) -> dict:
    import torch

    from explore_to_improve.attempts import go_on
    from explore_to_improve.policy import train
    from explore_to_improve.square import SquareWorld

    torch.set_num_threads(workers)
    began = time.time()
    policies = torch.load(RESULTS / f"seed_{seed}.pt", weights_only=False)
    world, kept = SquareWorld(workers), np.load(RESULTS / f"seed_{seed}.npz")
    lessons = people(world, file, kept["order"][:FIRST])
    starts = np.array([path[0] for path in people(world, file, kept["order"][FIRST:][kept["failed"]])])
    rescued, used = retry(world, policies["exploring"], starts, np.random.default_rng([7, seed]))
    found = list(rescued.values())
    policies["explored"] = train(world, lessons + found, seed, EPOCHS)
    scenes, solved = np.repeat(kept["scenes"][:SCENES], AGAIN, axis=0), {}
    for name in POLICIES:
        _, done = go_on(world, policies[name], scenes, 0, np.random.default_rng([8, seed]))
        solved[name] = done.reshape(-1, AGAIN).sum(axis=1).tolist()
    world.close()
    return {
        "seed": seed,
        "tries": {"own": kept["used"].tolist(), "explored": used.tolist()},  # the try that rescued each failure, or 0
        "steps": [len(path) - 1 for path in found],
        "grasps": grasps(found),
        "solved": solved,  # of two tries in each test scene
        "minutes": round((time.time() - began) / 60, 1),
    }


def work(job: tuple) -> None:
    result = repetition(*job)
    (RESULTS / f"explored_{result['seed']}.json").write_text(json.dumps(result))
    print(f"seed {result['seed']}: {result['minutes']} minutes", flush=True)


def report() -> dict:
    """The table: the average of all repetitions, with intervals over the repetitions (Student's t)."""
    runs = [json.loads(path.read_text()) for path in sorted(RESULTS.glob("explored_*.json"))]
    solved = {name: np.array([run["solved"][name] for run in runs]) for name in POLICIES}
    tries = {name: [np.array(run["tries"][name]) for run in runs] for name in POLICIES}
    rates = {
        "success": {name: 100 * counts.mean(axis=1) / AGAIN for name, counts in solved.items()},
        "failures rescued": {name: np.array([100 * np.mean(used > 0) for used in tries[name]]) for name in POLICIES},
        "never solved": {name: 100 * (counts == 0).mean(axis=1) for name, counts in solved.items()},
        "always solved": {name: 100 * (counts == AGAIN).mean(axis=1) for name, counts in solved.items()},
    }
    out: dict = {"repetitions": len(runs)}
    for words, rate in rates.items():
        out[words] = {name: over_seeds(values) for name, values in rate.items()}
        out[words]["explored - own"] = over_seeds(rate["explored"] - rate["own"])
    print(json.dumps(out, indent=1))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", nargs="?", help="low_dim_v141.hdf5, the 200 demonstrations of one person")
    parser.add_argument("--seeds", type=numbers, default=[0], help="one, or from-to")
    parser.add_argument("--jobs", type=int, default=1, help="so many repetitions at the same time")
    parser.add_argument("--workers", type=int, default=4, help="processor cores for each repetition")
    parser.add_argument("--report", action="store_true", help="only print the table")
    options = parser.parse_args()
    if not options.report:
        if options.file is None:
            parser.error("the file with the demonstrations is missing")
        jobs, running = [(seed, options.file, options.workers) for seed in options.seeds], []
        for job in jobs:  # each repetition starts processes of its own, so these must not be daemons
            while sum(process.is_alive() for process in running) >= options.jobs:
                time.sleep(1)
            running.append(multiprocessing.get_context("spawn").Process(target=work, args=(job,)))
            running[-1].start()
        for process in running:
            process.join()
    report()


if __name__ == "__main__":
    main()
