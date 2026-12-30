"""When is exploring worth it, and what does practice change? Two questions to the policies of improve_square.py.

    python scripts/improve_square.py low_dim_v141.hdf5 --seeds 0-9 --jobs 4 --keep   # first, and with --keep
    python scripts/explain_square.py low_dim_v141.hdf5 --seeds 0-9 --jobs 4
    python scripts/explain_square.py --report                                        # the table from the saved results

1. When is exploring worth it? The first policy has tried each of its failures up to ten times. In some of them it only
   had bad luck: a retry worked. The others are hard: none of the ten did. Now every failure gets five new tries in each
   of three ways: by the policy itself, exploring as in SOE in every plan, and exploring in every other plan.
2. What does practice change? Each policy tries 100 of the new test scenes five more times. How many does it always
   solve, how many never? And how far apart are ten of its plans for the same moment?

The rules, written down before the runs. Exploring is worth it for one kind of failure if the whole 95 % interval of its
lead over the policy itself lies above zero, and does harm if it lies below, over the ten repetitions (Student's t). The
comparison that counts is the one on hard failures, exploring in every other plan. Practice makes a policy surer if more
scenes are always solved, and more able if fewer are never solved, by the same kind of interval.

The first question was asked after four repetitions had given a hint: there, one try with exploring had saved 13 of 82
hard failures. All tries that are counted here are new. The second question had been asked in the study before.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time

import numpy as np

from explore_to_improve.stats import over_seeds
from improve_square import FIRST, RESULTS, numbers, people

AGAIN = 5  # new tries of each failure in each way, and of each test scene
SCENES = 100  # of the 300 test scenes
WAYS = ("itself", "every plan", "every second plan")
POLICIES = ("before", "own", "shown")


class EverySecond:
    """Explores in every other plan, beginning with the first. For episodes that all begin at the same time."""

    def __init__(self, explorer):
        self.explorer, self.size, self.plans = explorer, explorer.size, 0

    def plan(self, observations: np.ndarray, noise: np.ndarray) -> np.ndarray:
        self.plans += 1
        itself = self.explorer.policy
        return self.explorer.plan(observations, noise) if self.plans % 2 else itself.plan(observations, noise[:, : itself.size])  # fmt: skip


def count(world, policy, states: np.ndarray, rng) -> list[int]:
    """How many of five new tries work in each scene."""
    from explore_to_improve.attempts import go_on

    _, solved = go_on(world, policy, np.repeat(states, AGAIN, axis=0), 0, rng)
    return solved.reshape(len(states), AGAIN).sum(axis=1).tolist()


def repetition(seed: int, file: str, workers: int) -> dict:
    import torch

    from explore_to_improve.practice import spread
    from explore_to_improve.square import SquareWorld

    torch.set_num_threads(workers)
    began = time.time()
    policies = torch.load(RESULTS / f"seed_{seed}.pt", weights_only=False)
    world, kept = SquareWorld(workers), np.load(RESULTS / f"seed_{seed}.npz")
    failed = kept["order"][FIRST:][kept["failed"]]
    starts = np.array([path[0] for path in people(world, file, failed)])
    explorer, scenes = policies["exploring"], kept["scenes"][:SCENES]
    ways = dict(zip(WAYS, (policies["before"], explorer, EverySecond(explorer))))
    out = {
        "seed": seed,
        "tries": kept["used"].tolist(),  # what was known before: which of the ten retries worked, or 0
        "failures": {way: count(world, policy, starts, np.random.default_rng([4, seed, n])) for n, (way, policy) in enumerate(ways.items())},
        "scenes": {name: count(world, policies[name], scenes, np.random.default_rng([5, seed])) for name in POLICIES},
        "apart": {name: spread(world, policies[name], scenes) for name in POLICIES},
        "minutes": round((time.time() - began) / 60, 1),
    }  # fmt: skip
    world.close()
    return out


def work(job: tuple) -> None:
    result = repetition(*job)
    (RESULTS / f"why_{result['seed']}.json").write_text(json.dumps(result))
    print(f"seed {result['seed']}: {result['minutes']} minutes", flush=True)


def report() -> dict:
    runs = [json.loads(path.read_text()) for path in sorted(RESULTS.glob("why_*.json"))]
    out: dict = {"repetitions": len(runs), "failures": {}, "scenes": {}}
    for kind in ("all", "unlucky", "hard"):
        rows = []
        for run in runs:
            tries = np.array(run["tries"])
            these = {"all": tries >= 0, "unlucky": tries > 0, "hard": tries == 0}[kind]
            rows.append([100 * np.mean(np.array(run["failures"][way])[these]) / AGAIN for way in WAYS])
        rates = np.array(rows)
        out["failures"][kind] = {
            "a repetition": float(np.mean([sum((np.array(run["tries"]) == 0) if kind == "hard" else (np.array(run["tries"]) > 0) if kind == "unlucky" else np.ones(len(run["tries"]))) for run in runs])),
            **{way: over_seeds(rates[:, n]) for n, way in enumerate(WAYS)},
            **{f"{way} - itself": over_seeds(rates[:, n] - rates[:, 0]) for n, way in enumerate(WAYS) if n},
        }  # fmt: skip
    share = lambda run, name, times: 100 * np.mean(np.array(run["scenes"][name]) == times)  # noqa: E731
    for words, times in (("never", 0), ("always", AGAIN)):
        rates = np.array([[share(run, name, times) for name in POLICIES] for run in runs])
        out["scenes"][words] = {
            **{name: over_seeds(rates[:, n]) for n, name in enumerate(POLICIES)},
            **{f"{name} - before": over_seeds(rates[:, n] - rates[:, 0]) for n, name in enumerate(POLICIES) if n},
        }
    apart = np.array([[run["apart"][name] for name in POLICIES] for run in runs])
    out["apart"] = {name: over_seeds(apart[:, n]) for n, name in enumerate(POLICIES)}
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
