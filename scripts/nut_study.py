"""The small task from start to end: learn from 40 demonstrations, fail, look back, practise, learn again.

    python scripts/nut_study.py                            # one training and one round of practice: minutes on a laptop
    python scripts/nut_study.py --seeds 10-19 --rounds 3 --ways own_failed own_solved shown_failed shown_solved \\
                                --look-back --jobs 14      # the numbers of the README: about ten hours of one core

Every line of work is one file in results/nut. A file that is already there is not computed again. At the end, the script
sums up all files of the folder, and with --write it also saves the summary. docs/small_task.md explains the comparisons
and the rules that were fixed before the final runs.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from failforward.attempts import go_on
from failforward.demonstrator import demonstrate
from failforward.nut import NutWorld
from failforward.policy import train
from failforward.practice import cut, spread, try_again
from failforward.rescue import look_back, nearest_elsewhere
from failforward.stats import interval, over_seeds, wilson

DEMOS = 40  # demonstrations for the first policy
PRACTICE, TRIES = 200, 10  # new scenes in every round, and more tries at each failure
TEST, REPEAT = 200, 5  # test scenes, the same for every policy, and tries on each
LOOK, BACK, AGAIN = 100, 20, 10  # scenes to look back at, tries from every moment, tries with the same first plan
WAYS = {  # where the new episodes of a round come from: who solves the scene, and what the policy had made of it before
    "own_failed": "failed scenes, solved by the policy itself after more tries",
    "own_solved": "as many scenes it had solved at once, by the policy itself",
    "shown_failed": "the same failed scenes, shown by the demonstrator",
    "shown_solved": "the same solved scenes, shown by the demonstrator",
}

COMPARED = (  # does it matter where the scenes come from, and who solves them?
    ("own_failed", "own_solved"),
    ("shown_failed", "own_failed"),
    ("shown_failed", "shown_solved"),
    ("shown_solved", "own_solved"),
)


def demonstrations(world: NutWorld, seed: int) -> list[np.ndarray]:
    """The first lessons: every seed has demonstrations of its own."""
    shown = demonstrate(world, world.scenes(10_000 + 1_000 * seed, DEMOS + 10), seed)
    return [cut(world, path) for path in shown[world.solved(shown).any(axis=1)]][:DEMOS]


def practice_scenes(world: NutWorld, seed: int, number: int, count: int) -> np.ndarray:
    """New scenes for every seed and every round; round 0 is only looked back at."""
    return world.scenes(100_000 + 10_000 * seed + 1_000 * number, count)


def examine(world: NutWorld, policy) -> dict:
    """How often each test scene is solved, and how different the plans are in demonstrations it has never seen."""
    states = np.repeat(world.scenes(2_000, TEST), REPEAT, axis=0)
    _, done = go_on(world, policy, states, 0, np.random.default_rng(0))
    shown = demonstrate(world, world.scenes(6_000, 20), 0)
    moments = shown[world.solved(shown).any(axis=1)][:, 5:35:10].reshape(-1, shown.shape[2])
    return {"solved": done.reshape(TEST, REPEAT).sum(axis=1).tolist(), "spread": spread(world, policy, moments)}


def practise(world: NutWorld, seed: int, way: str, rounds: int, keep: dict | None = None) -> dict:
    """Rounds of practice. The four ways differ in one thing only: which episodes are added to the lessons.

    The policy of every round is put into ``keep``, if there is one.
    """
    learned, keep = demonstrations(world, seed), {} if keep is None else keep
    policy = keep[0] = train(world, learned, seed)
    result = [{"episodes": len(learned), **examine(world, policy)}]
    for number in range(1, rounds + 1):
        rng = np.random.default_rng([seed, number])
        states = practice_scenes(world, seed, number, PRACTICE)
        paths, done = go_on(world, policy, states, 0, rng)
        failed = np.flatnonzero(~done)
        rescued, used = try_again(world, policy, states[failed], TRIES, rng)
        who, where = way.split("_")
        if where == "failed":  # those that were rescued: a scene that no try has solved is not shown either
            scenes = failed[sorted(rescued)]
        else:  # as many of those that needed no practice
            scenes = rng.permutation(np.flatnonzero(done))[: len(rescued)]
        if who == "shown":
            shown = demonstrate(world, states[scenes], 1_000 * number + seed)
            new = [cut(world, path) for path in shown[world.solved(shown).any(axis=1)]]
        else:
            new = list(rescued.values()) if where == "failed" else [cut(world, paths[scene]) for scene in scenes]
        learned += new
        policy = keep[number] = train(world, learned, 1_000 * number + seed)
        practice = {"failed": len(failed), "used": used.tolist(), "added": len(new)}
        result.append({**practice, "episodes": len(learned), **examine(world, policy)})
    return {"rounds": result}


def look(world: NutWorld, seed: int) -> dict:
    """What is in a failure? Go back to every moment, and try the rescues again: at home and elsewhere."""
    policy, rng = train(world, demonstrations(world, seed), seed), np.random.default_rng([seed, 0])
    paths, done = go_on(world, policy, practice_scenes(world, seed, 0, LOOK), 0, rng)
    failed = paths[~done]
    found = look_back(world, policy, failed, BACK, seed)
    # every moment after the start from which at least one try has worked
    episode, moment = np.nonzero(found.success[:, 1:].any(axis=2))
    moment += 1
    states, plans = failed[episode, moment * world.chunk], found.plan[episode, moment]
    other, distance = nearest_elsewhere(policy, world.observe(states), episode)
    result = {"episode": episode, "moment": moment, "distance": distance.round(4)}
    for name, first in (("fresh", None), ("same", plans), ("borrowed", plans[other])):
        begin = None if first is None else np.repeat(first, AGAIN, axis=0)
        _, good = go_on(world, policy, np.repeat(states, AGAIN, axis=0), np.repeat(moment, AGAIN), rng, begin)
        result[name] = good.reshape(-1, AGAIN).sum(axis=1)
    # moments count as alike when they are closer than two moments of one episode, half a second apart, usually are
    seen = (
        np.stack([world.observe(failed[:, at]) for at in range(0, world.steps + 1, world.chunk)], axis=1)
        / policy.seen[1]
    )
    step = np.linalg.norm(np.diff(seen, axis=1), axis=2) / np.sqrt(seen.shape[2])
    alike = float(np.median(step[step > 0]))
    lists = {name: values.tolist() for name, values in result.items()}
    return {
        "scenes": LOOK,
        "tries": BACK,
        "again": AGAIN,
        "chance": found.success.sum(axis=2).tolist(),
        "alike": alike,
        **lists,
    }


def work(job: tuple[int, str, int, int, Path]) -> str:
    """One line of work, in a process of its own."""
    seed, part, rounds, threads, folder = job
    file = folder / f"{part}_{seed}.json"
    if file.exists() and (part == "look_back" or len(json.loads(file.read_text())["rounds"]) > rounds):
        return f"{file.name} is there"
    torch.set_num_threads(threads)
    world, begin = NutWorld(threads), time.time()
    result = look(world, seed) if part == "look_back" else practise(world, seed, part, rounds)
    file.write_text(json.dumps(result) + "\n")
    return f"{file.name} took {time.time() - begin:.0f} s"


# ---------------------------------------------------------------------------------------------------- the summary


def rate(rounds: list[dict], number: int) -> float:
    return 100 * float(np.mean(rounds[number]["solved"])) / REPEAT


def share(rounds: list[dict], number: int, times: int) -> float:
    """The share of test scenes that are solved in so many of the tries."""
    return 100 * float(np.mean(np.array(rounds[number]["solved"]) == times))


def rate_where_never(rounds: list[dict], number: int) -> float:
    """Success in the test scenes that the first policy has solved in none of its tries."""
    never = np.array(rounds[0]["solved"]) == 0
    return 100 * float(np.mean(np.array(rounds[number]["solved"])[never])) / REPEAT


def estimate(values: list[float]) -> dict:
    """The mean of one value per seed, with an interval where there are enough of them."""
    names = ("value", "low", "high")
    return dict(zip(names, (round(x, 2) for x in over_seeds(values)))) if len(values) > 2 else {"value": round(float(np.mean(values)), 2)}  # fmt: skip


def summary(folder: Path) -> dict:
    """All numbers of the small task from the files of the folder."""
    files = {part: {} for part in (*WAYS, "look_back")}
    for file in sorted(folder.glob("*.json")):
        part, seed = file.stem.rsplit("_", 1)
        files[part][int(seed)] = json.loads(file.read_text())
    told: dict = {"settings": {"demonstrations": DEMOS, "practice_scenes": PRACTICE, "tries": TRIES, "test_scenes": TEST, "test_tries": REPEAT}}  # fmt: skip
    told["practice"] = {}
    for way in WAYS:
        runs = {seed: result["rounds"] for seed, result in files[way].items()}
        if not runs:
            continue
        rounds = []
        for number in range(min(map(len, runs.values()))):
            row = {"solved": estimate([rate(run, number) for run in runs.values()])}
            row["seeds"] = {seed: round(rate(run, number), 1) for seed, run in runs.items()}
            row["never"], row["always"] = (
                estimate([share(run, number, times) for run in runs.values()]) for times in (0, REPEAT)
            )
            row["times"] = [
                round(float(np.mean([share(run, number, times) for run in runs.values()])), 2)
                for times in range(REPEAT + 1)
            ]
            for name in ("spread", "episodes"):
                row[name] = estimate([run[number][name] for run in runs.values()])
            if number:
                row["where_never_before"] = estimate([rate_where_never(run, number) for run in runs.values()])
                row["gain"] = estimate([rate(run, number) - rate(run, number - 1) for run in runs.values()])
                row["gain_so_far"] = estimate([rate(run, number) - rate(run, 0) for run in runs.values()])
                row["failed"] = estimate([run[number]["failed"] for run in runs.values()])
                row["rescued"] = estimate([100 * np.mean(np.array(run[number]["used"]) > 0) for run in runs.values()])
                row["at_the_first_try"] = estimate(
                    [100 * np.mean(np.array(run[number]["used"]) == 1) for run in runs.values()]
                )
            rounds.append(row)
        told["practice"][way] = rounds
    for one, other in COMPARED:
        both = sorted(files[one].keys() & files[other].keys())
        pairs = [(files[one][seed]["rounds"], files[other][seed]["rounds"]) for seed in both]
        last = min((min(len(a), len(b)) for a, b in pairs), default=0)
        told[f"{one}_minus_{other}"] = [
            estimate([rate(a, number) - rate(b, number) for a, b in pairs]) for number in range(1, last)
        ]
    if files["look_back"]:
        told["look_back"] = looked(list(files["look_back"].values()))
    return told


def looked(results: list[dict]) -> dict:
    """The failures of all seeds together."""
    chance = np.concatenate([np.array(result["chance"]) for result in results]) / results[0]["tries"]
    later = int((chance[:, 1:] > 0).any(axis=1).sum())
    edge = np.array([np.flatnonzero(row >= 0.2).max(initial=-1) for row in chance])
    told = {"failures": len(chance), "of_scenes": sum(result["scenes"] for result in results)}
    told["saved_after_the_start"] = dict(zip(("value", "low", "high"), (round(100 * x, 1) for x in (later / len(chance), *wilson(later, len(chance))))))  # fmt: skip
    told["chance_by_moment"] = [dict(zip(("value", "low", "high"), (round(100 * x, 1) for x in interval(column)))) for column in chance.T]  # fmt: skip
    told["last_way_out"] = {str(moment): int((edge == moment).sum()) for moment in range(-1, chance.shape[1])}
    again = results[0]["again"]
    rows = {name: [] for name in ("fresh", "same", "borrowed", "borrowed_alike")}
    moments = {"all": 0, "alike": 0}
    for result in results:
        columns = {name: np.array(result[name]) for name in ("episode", "distance", "fresh", "same", "borrowed")}
        near = columns["distance"] < result["alike"]
        moments["all"] += len(near)
        moments["alike"] += int(near.sum())
        for episode in np.unique(columns["episode"]):
            mine = columns["episode"] == episode
            fresh = columns["fresh"][mine].mean() / again
            rows["fresh"].append(fresh)
            rows["same"].append(columns["same"][mine].mean() / again)
            rows["borrowed"].append(columns["borrowed"][mine].mean() / again)
            if (mine & near).any():
                rows["borrowed_alike"].append((columns["borrowed"] - columns["fresh"])[mine & near].mean() / again)
    fresh = np.array(rows["fresh"])
    compared = {"fresh": fresh, "same": np.array(rows["same"]), "borrowed": np.array(rows["borrowed"])}
    compared |= {"same_minus_fresh": compared["same"] - fresh, "borrowed_minus_fresh": compared["borrowed"] - fresh}
    compared["borrowed_minus_fresh_where_alike"] = np.array(rows["borrowed_alike"])
    told["again"] = {"failures": len(fresh), "moments": moments} | {
        name: dict(zip(("value", "low", "high"), (round(100 * x, 1) for x in interval(values)))) for name, values in compared.items() if len(values)
    }  # fmt: skip
    return told


def text(number: dict, unit: str = " %", sign: str = "") -> str:
    ends = f" [{number['low']:{sign}.1f}, {number['high']:{sign}.1f}]" if "low" in number else ""
    return f"{number['value']:{sign}.1f}{unit}{ends}"


def tell(told: dict) -> None:
    """The summary in words."""
    if "look_back" in told:
        look, again = told["look_back"], told["look_back"]["again"]
        print(
            f"\n{look['failures']} failures in {look['of_scenes']} scenes, each taken back to its {len(look['chance_by_moment'])} moments"
        )
        print(f"  can still be saved after the start   {text(look['saved_after_the_start'])}")
        print(
            "  success from each moment             "
            + " ".join(f"{row['value']:.0f}" for row in look["chance_by_moment"])
            + " %"
        )
        for name, words in (
            ("fresh", "a new plan"),
            ("same", "the plan that had worked"),
            ("borrowed", "one borrowed elsewhere"),
        ):
            print(f"  where a try had worked, {words:<25} {text(again[name])}")
        for name in ("same_minus_fresh", "borrowed_minus_fresh", "borrowed_minus_fresh_where_alike"):
            if name in again:
                print(f"  {name.replace('_', ' '):<36} {text(again[name], ' points', '+')}")
    for way, rounds in told["practice"].items():
        print(f"\npractice: {WAYS[way]} ({len(rounds[0]['seeds'])} seeds)")
        for number, row in enumerate(rounds):
            line = f"  {'before' if not number else f'round {number}'}: solved {text(row['solved'])}"
            line += f", never {row['never']['value']:.0f} %, always {row['always']['value']:.0f} %, plans {row['spread']['value']:.1f} mm apart"
            if number:
                line += f", gain {text(row['gain'], '', '+')}, {row['failed']['value']:.0f} failures, {row['rescued']['value']:.0f} % rescued"
            print(line)
    for one, other in COMPARED:
        if told[f"{one}_minus_{other}"]:
            rows = "; ".join(text(row, "", "+") for row in told[f"{one}_minus_{other}"])
            print(f"\n{one} minus {other}, round by round: {rows}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", default="0", help="for example 0, 0,1,2 or 10-19")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--ways", nargs="*", default=["own_failed"], choices=list(WAYS))
    parser.add_argument("--look-back", action="store_true", help="also go back to every moment of some failures")
    parser.add_argument("--jobs", type=int, default=1, help="how many to compute at the same time, with one core each")
    parser.add_argument("--folder", type=Path, default=Path("results/nut"))
    parser.add_argument("--write", type=Path, help="save the summary here")
    chosen = parser.parse_args()
    ends = [part.split("-") for part in chosen.seeds.split(",")]
    seeds = [seed for part in ends for seed in range(int(part[0]), int(part[-1]) + 1)]
    chosen.folder.mkdir(parents=True, exist_ok=True)
    threads = 1 if chosen.jobs > 1 else min(8, os.cpu_count() or 1)
    parts = [*chosen.ways, *(["look_back"] if chosen.look_back else [])]
    jobs = [(seed, part, chosen.rounds, threads, chosen.folder) for part in parts for seed in seeds]
    if chosen.jobs > 1:
        with ProcessPoolExecutor(chosen.jobs, multiprocessing.get_context("spawn")) as pool:
            for line in pool.map(work, jobs):
                print(line, flush=True)
    else:
        for job in jobs:
            print(work(job), flush=True)
    told = summary(chosen.folder)
    tell(told)
    if chosen.write:
        chosen.write.write_text(json.dumps(told, indent=1) + "\n")


if __name__ == "__main__":
    main()
