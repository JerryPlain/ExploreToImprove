"""One round of self-improvement on RoboMimic's Square, on a CPU, and a yardstick: what would a person have added?

RoboMimic has 200 demonstrations of the task Square by one skilled person. A first policy learns from 30 of them. Then it
acts in the scenes in which the other 170 begin, and tries every failure again, up to ten times. For each scene that it
rescues there are now two solutions, its own and the person's. One new policy learns from the robot's, one from the
person's; the scenes, their number and everything else are the same. All are tested in 300 new scenes.

    curl -LO http://downloads.cs.stanford.edu/downloads/rt_benchmark/square/ph/low_dim_v141.hdf5
    python scripts/improve_square.py low_dim_v141.hdf5 --quick               # to see it run: under ten minutes
    python scripts/improve_square.py low_dim_v141.hdf5                       # one repetition
    python scripts/improve_square.py low_dim_v141.hdf5 --seeds 0-9 --jobs 4  # all ten, four at a time
    python scripts/improve_square.py --report                                # the table from the saved results

The rule, written down before the ten runs: the person's solutions teach more if the whole 95 % interval of the
difference in success lies above zero, over the ten repetitions (Student's t); less, if it lies below; otherwise it stays
open. Each repetition has other demonstrations, other scenes and other trainings. Reported besides, without a rule: what
both ways gain, how many failures are rescued, how the solutions differ, and whether one retry works more often when the
robot explores as in SOE. Before, only the first policy had been tried, to choose 30 demonstrations and 500 epochs.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np

from explore_to_improve.stats import over_seeds

RESULTS = Path(__file__).resolve().parents[1] / "results" / "square"
QUICK = {"epochs": 100, "practised": 30, "scenes": 60}  # a short look, saved nowhere: too little to say anything
DEMONSTRATIONS = 200
FIRST = 30  # the first policy learns from so many of them
TRIES = 10  # so often a failure is tried again
SCENES = 300  # of the test
EPOCHS = 500


def people(world, file: str, rows) -> list[np.ndarray]:
    """Demonstrations of RoboMimic as paths, each up to its success."""
    import h5py

    from explore_to_improve.practice import cut

    with h5py.File(file) as data:
        shown = [(data[f"data/demo_{row}/states"][()], data[f"data/demo_{row}/actions"][()]) for row in rows]
    return [cut(world, world.recorded(states, actions)) for states, actions in shown]


def grasps(paths: list[np.ndarray]) -> list[int]:
    """How often the gripper closes in each episode."""
    from explore_to_improve.square import COMMAND

    return [int((np.diff((path[:, COMMAND.stop - 1] > 0).astype(int)) == 1).sum()) for path in paths]


def poses(states: np.ndarray) -> np.ndarray:
    """Only what one can see: the joints of the arm, the fingers and the nut."""
    from explore_to_improve.square import JAWS, NUT

    return states[..., np.r_[1 : JAWS.stop, NUT]].astype("f4")


def repetition(
    seed: int,
    file: str,
    workers: int,
    epochs: int,
    first: int,
    keep: bool,
    practised: int = DEMONSTRATIONS,
    scenes: int = SCENES,
) -> dict:
    """The whole experiment once: other demonstrations, other scenes, another training."""
    import torch

    from explore_to_improve.attempts import go_on
    from explore_to_improve.explore import learn_to_explore
    from explore_to_improve.policy import train
    from explore_to_improve.practice import spread, try_again
    from explore_to_improve.square import SquareWorld

    torch.set_num_threads(workers)  # it learns while the simulation waits
    began, rng = time.time(), np.random.default_rng([2, seed])
    world = SquareWorld(workers)
    order = np.random.default_rng([1, seed]).permutation(DEMONSTRATIONS)
    shown = people(world, file, order)
    lessons, others = shown[:first], shown[first : first + practised]

    policies = {"before": train(world, lessons, seed, epochs)}
    starts = np.array([path[0] for path in others])
    attempts, solved = go_on(world, policies["before"], starts, 0, rng)
    failed = np.flatnonzero(~solved)
    rescued, used = try_again(world, policies["before"], starts[failed], TRIES, rng)
    explorer = learn_to_explore(world, policies["before"], lessons, seed, epochs)
    _, explored = go_on(world, explorer, starts[failed], 0, rng)
    own, persons = list(rescued.values()), [others[failed[scene]] for scene in rescued]
    policies["own"] = train(world, lessons + own, seed, epochs)
    policies["shown"] = train(world, lessons + persons, seed, epochs)

    places = world.scenes(1_000_000 * (seed + 1), scenes)
    same = [3, seed]  # every policy gets the same random numbers
    tests = {name: go_on(world, policy, places, 0, np.random.default_rng(same)) for name, policy in policies.items()}
    apart = {
        "itself": spread(world, policies["before"], starts[failed]),
        "exploring": spread(world, explorer, starts[failed]),
    }
    if keep:
        attempts = {"attempts": attempts} | {f"test_{name}": paths for name, (paths, _) in tests.items()}
        solutions = {"solutions_own": np.concatenate(own), "solutions_shown": np.concatenate(persons)}
        np.savez_compressed(
            RESULTS / f"seed_{seed}.npz",
            **{name: poses(states) for name, states in (attempts | solutions).items()},
            **{"scenes": places, "order": order, "failed": failed, "used": used, "rescued": list(rescued)},
        )
        policies["exploring"] = explorer
        torch.save(policies, RESULTS / f"seed_{seed}.pt")
    world.close()
    return {
        "seed": seed,
        "demonstrations": first,
        "epochs": epochs,
        "practised": len(others),
        "failed": len(failed),
        "tries": used.tolist(),  # the number of the try that rescued each failure, or 0
        "explored": explored.astype(int).tolist(),  # one more try of each, with SOE's exploration
        "apart": apart,  # its plans for the same moment, in millimetres
        "steps": {"own": [len(path) - 1 for path in own], "shown": [len(path) - 1 for path in persons]},
        "grasps": {"own": grasps(own), "shown": grasps(persons)},
        "solved": {name: success.astype(int).tolist() for name, (_, success) in tests.items()},
        "minutes": round((time.time() - began) / 60, 1),
    }


def work(job: tuple) -> None:
    result = repetition(*job)
    (RESULTS / f"seed_{result['seed']}.json").write_text(json.dumps(result))
    say(result)


def say(result: dict) -> None:
    rates = {name: round(100 * np.mean(solved), 1) for name, solved in result["solved"].items()}
    rescued = sum(number > 0 for number in result["tries"])
    print(f"seed {result['seed']}: {rescued} of {result['failed']} failures rescued; success in % {rates}", flush=True)


def report() -> dict:
    """The table: the average of all repetitions, with intervals over the repetitions (Student's t)."""
    runs = [json.loads(path.read_text()) for path in sorted(RESULTS.glob("seed_*.json"))]
    rate = {name: np.array([100 * np.mean(run["solved"][name]) for run in runs]) for name in ("before", "own", "shown")}
    share = lambda run, way: np.mean(np.array(run["grasps"][way]) > 1)  # noqa: E731
    out = {
        "repetitions": len(runs),
        "success": {name: over_seeds(values) for name, values in rate.items()},
        "gain": {
            "own - before": over_seeds(rate["own"] - rate["before"]),
            "shown - before": over_seeds(rate["shown"] - rate["before"]),
            "shown - own": over_seeds(rate["shown"] - rate["own"]),
        },
        "failed": float(np.mean([run["failed"] / run["practised"] for run in runs])),
        "rescued": float(np.mean([np.mean(np.array(run["tries"]) > 0) for run in runs])),
        "one more try": {
            "itself": over_seeds(np.array([100 * np.mean(np.array(run["tries"]) == 1) for run in runs])),
            "exploring": over_seeds(np.array([100 * np.mean(run["explored"]) for run in runs])),
        },
        "apart": {way: float(np.mean([run["apart"][way] for run in runs])) for way in ("itself", "exploring")},
        "added": float(np.mean([len(run["steps"]["own"]) for run in runs])),
        "steps": {way: float(np.mean([np.mean(run["steps"][way]) for run in runs])) for way in ("own", "shown")},
        "grasped twice": {way: float(np.mean([share(run, way) for run in runs])) for way in ("own", "shown")},
    }
    print(json.dumps(out, indent=1))
    return out


def numbers(text: str) -> list[int]:
    first, _, last = text.partition("-")
    return list(range(int(first), int(last or first) + 1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", nargs="?", help="low_dim_v141.hdf5, the 200 demonstrations of one person")
    parser.add_argument("--seeds", type=numbers, default=[0], help="one, or from-to")
    parser.add_argument("--jobs", type=int, default=1, help="so many repetitions at the same time")
    parser.add_argument("--workers", type=int, default=4, help="processor cores for each repetition")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--demonstrations", type=int, default=FIRST, help="for the first policy")
    parser.add_argument("--keep", action="store_true", help="also save the policies and the paths of the test")
    parser.add_argument("--quick", action="store_true", help="only to see it run: shorter in every way, saves nothing")
    parser.add_argument("--report", action="store_true", help="only print the table")
    options = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if not options.report:
        if options.file is None:
            parser.error("the file with the demonstrations is missing")
        if options.quick:
            say(repetition(options.seeds[0], options.file, options.workers, first=FIRST, keep=False, **QUICK))
            return
        rest = (options.file, options.workers, options.epochs, options.demonstrations, options.keep)
        jobs = [(seed, *rest) for seed in options.seeds]
        if options.jobs == 1:
            for job in jobs:
                work(job)
        else:  # each repetition starts processes of its own, so these must not be daemons
            running: list[multiprocessing.Process] = []
            for job in jobs:
                while len(running) >= options.jobs:
                    time.sleep(1)
                    running = [process for process in running if process.is_alive()]
                running.append(multiprocessing.get_context("spawn").Process(target=work, args=(job,)))
                running[-1].start()
            for process in running:
                process.join()
    report()


if __name__ == "__main__":
    main()
