"""Write the data of the demo page: ten tries in each scene to watch, the rounds of practice, and the numbers of the study.

    python scripts/export_web_demo.py --simulate 8     # on 8 cores; needs the results of all three experiments on Square
    python scripts/export_web_demo.py                  # with the tries that were simulated before
    python scripts/export_web_demo.py --numbers-only   # keeps the tries that are on the page

The page shows the first test scenes of one repetition, all of them, from never to always solved. A few scenes can be
far from the average by chance, so it takes the repetition in which these scenes are nearest to the average of all ten,
measured by the five tries of explain_square.py. The ten tries that the page shows are new ones.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA, RESULTS = ROOT / "docs/demo/data", ROOT / "results/square"
WAYS = ("before", "exploring", "after")
SHOWN, TRIES = 24, 10  # test scenes on the page, and tries in each
EVERY = 2  # of the 20 moments in a second, every second one is kept
# whole numbers for joints (radians), fingers and nut (metres) and the nut's quaternion
UNITS = np.array([7_000] * 7 + [400_000] * 2 + [16_000] * 3 + [32_000] * 4)
REPEAT = 5  # tries on each test scene of the study


# ------------------------------------------------------------------------------------------------------ tries to watch


def nearest_to_the_average() -> int:
    """The repetition whose first test scenes are nearest to the average of all, before practice and after it."""
    runs = [json.loads(path.read_text()) for path in sorted(RESULTS.glob("why_*.json"))]
    solved = np.array([[run["scenes"][name] for name in ("before", "own")] for run in runs])
    away = np.abs(solved[:, :, :SHOWN].mean(axis=2) - solved.mean(axis=(0, 2))).max(axis=1)
    return runs[int(away.argmin())]["seed"]


def simulate(seed: int, workers: int) -> None:
    """Ten tries in each of the first test scenes: before practice, exploring in every other plan, and after practice."""
    import torch

    from explain_square import EverySecond
    from explore_to_improve.attempts import go_on
    from explore_to_improve.square import SquareWorld
    from improve_square import poses

    torch.set_num_threads(workers)
    policies, kept = torch.load(RESULTS / f"seed_{seed}.pt", weights_only=False), np.load(RESULTS / f"seed_{seed}.npz")
    world, starts = SquareWorld(workers), np.repeat(kept["scenes"][:SHOWN], TRIES, axis=0)
    ways = {"before": policies["before"], "exploring": EverySecond(policies["exploring"]), "after": policies["own"]}
    out = {}
    for way, policy in ways.items():
        paths, solved = go_on(world, policy, starts, 0, np.random.default_rng([6, seed]))
        out |= {f"{way}_paths": poses(paths), f"{way}_solved": solved.reshape(SHOWN, TRIES)}
    np.savez_compressed(RESULTS / f"tries_{seed}.npz", **out)
    world.close()


def short(path: np.ndarray, won: bool) -> np.ndarray:
    """An attempt as whole numbers, ten rows for a second. One that succeeded ends when nothing moves any more."""
    if won:
        moves = np.abs(np.diff(path, axis=0)).max(axis=1) > 1e-6
        path = path[: np.flatnonzero(moves).max() + 2]
    path = np.concatenate([path[:-1:EVERY], path[-1:]])
    turns = path[:, 12:]  # a quaternion and its negative are the same turn: no jumps between them
    turns *= np.cumprod(np.r_[1, np.where((turns[1:] * turns[:-1]).sum(1) < 0, -1, 1)])[:, None]
    return np.round(path * UNITS).astype("<i2")


def tries(seed: int) -> dict:
    kept, pieces, ways = np.load(RESULTS / f"tries_{seed}.npz"), [], {}
    for way in WAYS:
        solved = kept[f"{way}_solved"]
        paths = [short(path, won) for path, won in zip(kept[f"{way}_paths"], solved.ravel())]
        rows = np.array([len(path) for path in paths]).reshape(solved.shape)
        ways[way] = {"solved": solved.astype(int).tolist(), "rows": rows.tolist()}
        pieces += paths
    # the difference to the row before is a small number, and small numbers take little space
    steps = np.concatenate([np.diff(path, axis=0, prepend=np.zeros((1, 16), "<i2")) for path in pieces])
    (DATA / "tries.bin.gz").write_bytes(gzip.compress(steps.T.astype("<i2").tobytes(), 9, mtime=0))
    count = {way: np.sum(ways[way]["solved"], axis=1).tolist() for way in WAYS}
    order = sorted(
        range(len(count["before"])), key=lambda n: (count["before"][n], count["after"][n], count["exploring"][n])
    )
    # it begins where practice has changed most
    first = max(order, key=lambda n: (count["after"][n] - count["before"][n], -n))
    return {
        "repetition": seed,
        "per_second": 20 // EVERY,
        "tries": TRIES,
        "units": UNITS.tolist(),
        "order": order,
        "first": first,
        "ways": ways,
    }


# ------------------------------------------------------------------------------------------------- rounds of practice


def in_order(first: list[int], last: list[int]) -> list[int]:
    """The scenes from the hardest to the easiest, so that a change is seen as a shift."""
    return sorted(range(len(first)), key=lambda scene: (first[scene], last[scene]))


def rounds(study: dict) -> dict:
    """200 test scenes of both tasks, five tries on each, before and after practice."""
    counts: dict = defaultdict(dict)
    for task in ("square", "transport"):
        with (ROOT / f"study/tables/{task}_tests.csv").open() as file:
            for row in csv.DictReader(file):
                if task == "square" and (row["epochs"], row["picked_by"], row["group"]) != ("350", "none", "1"):
                    continue
                key = (task, row["policy"], row.get("demonstrations", "300"), int(row.get("seed", 233)))
                counts[key][int(row["scene"])] = int(row["successes"])
    shown = {
        "square": {
            "before": ("base", "60"),
            "round 1": ("round_1", "60"),
            "round 2": ("round_2", "60"),
            "round 3": ("round_3", "60"),
        },
        "transport": {"before": ("base", "300"), "round 1": ("own_retries", "300")},
    }
    tasks = {}
    for task, chosen in shown.items():
        policies = {}
        for number, (name, (policy, demonstrations)) in enumerate(chosen.items()):
            keys = sorted(key for key in counts if key[:3] == (task, policy, demonstrations))
            seeds = np.array([[counts[key][scene] for scene in sorted(counts[key])] for key in keys])
            policies[name] = {
                "solved": seeds[0].tolist(),
                "trainings": len(seeds),
                "average": {
                    "solved": round(float(100 * seeds.mean() / REPEAT), 1),
                    "never": round(float(100 * (seeds == 0).mean()), 1),
                    "always": round(float(100 * (seeds == REPEAT).mean()), 1),
                },
            }
            if task == "square":  # how far apart ten plans for the same moment lie
                policies[name]["apart"] = round(study["practice"]["rounds"][str(number)]["spread"]["value"], 1)
        last = policies["round 3" if task == "square" else "round 1"]
        tasks[task] = {"order": in_order(policies["before"]["solved"], last["solved"]), "policies": policies}
    return tasks


# ------------------------------------------------------------------------------------------------ the study in numbers


def ideas(study: dict) -> list[dict]:
    """Every idea against the simplest thing one could do instead, by the step of the loop that it changes."""
    practised, explored, retries = study["practice"], study["reproduction"], study["exploring"]
    middle, luck, why = study["saved_from_the_middle"], study["skill_or_luck"], study["explained"]
    hardest, better = retries["by_luck"]["0_to_3"], study["practised_exploring"]["success"]["explored_minus_own"]

    def row(name: str, against: str, task: str, number: dict) -> dict:
        ends = [round(number[end], 1) for end in ("low", "high")]
        return {"name": name, "against": against, "task": task, "value": round(number["value"], 1), "ends": ends}

    plain, there = "plain retries", "a new random try there"
    return [
        {
            "title": "Try again",
            "about": "Each failure again from its start, up to ten times or more. What works joins the lessons.",
            "rows": [
                row("One round of plain retries", "the policy before", "Square", practised["plain"]["gain"]),
                row("", "", "Transport", study["first_loop"]["own_retries"]["gain"]),
                row("The second round", "the first", "Square", practised["rounds"]["2"]["gain"]),
                row("The third round", "the second", "Square", practised["rounds"]["3"]["gain"]),
            ],
        },
        {
            "title": "Explore",
            "about": "SOE disturbs what the policy thinks it sees, and with it the plan.",
            "rows": [
                row("One round with SOE, after 20 demonstrations", plain, "Square", explored["square"]["SOE_minus_DP"]),
                row("", "", "Transport", explored["transport"]["SOE_minus_DP"]),
                row("SOE in every step, after 300", plain, "Transport", retries["perturbed"]["gain"]),
                row("SOE in every other step, after 300", plain, "Transport", retries["every_other"]["gain"]),
                row("The same, only in the hardest failures", plain, "Transport", hardest["every_other_minus_policy"]),
                row("", "", "Square (CPU)", why["hard"]["every_second_plan_minus_itself"]),
                row("One round with SOE in every other step", plain, "Square (CPU)", better),
                row("SOE for one second of a failure", "the policy alone", "Square", middle["square"]["one_chunk_gain_checked"]),
                row("", "", "Transport", middle["transport"]["one_chunk_gain_checked"]),
            ],
        },
        {
            "title": "Keep a rescue as a skill",
            "about": "The changed second is stored, and used again.",
            "rows": [
                row("In the same place", there, "Square", luck["square"]["replay_gain"]),
                row("", "", "Transport", luck["transport"]["replay_gain"]),
                row("In a failure that looks alike", there, "Transport", study["transfer"]["borrowed_gain"]),
            ],
        },
        {
            "title": "Judge",
            "about": "A small network learns from the policy's own episodes which plans lead to success.",
            "rows": [
                row("Lessons from retries that it has steered", plain, "Square", practised["plain"]["scorer_minus_plain"]),
                row("", "", "Transport", study["first_loop"]["teacher_minus_own"]),
                row("Lessons from the good parts of failures, too", plain, "Square", study["value_credit"]["credit_1"]["minus_plain"]),
                row("It picks the best of ten plans while the robot acts", "the policy alone", "Square", practised["picking"]["60"]),
                row("", "", "Transport", study["picking"]["gain"]),
            ],
        },
    ]  # fmt: skip


def exploring(study: dict) -> list[dict]:
    """How many tries work when the policy tries again and when it explores, from the hardest failures to the easiest."""

    def task(name: str, sorted_by: str, numbers: dict, kinds: dict[str, str], ways: tuple[str, str, str]) -> dict:
        ends = ("value", "low", "high")
        shares = [[[round(numbers[kind][way][end], 1) for end in ends] for kind in kinds] for way in ways]
        return {
            "task": name,
            "sorted_by": sorted_by,
            "kinds": list(kinds.values()),
            "failures": [round(numbers[kind]["failures"]["value"]) for kind in kinds],
            "itself": shares[0],
            "every_second": shares[1],
            "every": shares[2],
        }

    return [
        task(
            "Transport, 300 demonstrations",
            "how many of ten other retries work",
            study["exploring"]["by_luck"],
            {"0_to_3": "0 to 3", "4_to_5": "4 or 5", "6_to_7": "6 or 7", "8_to_10": "8 to 10"},
            ("policy", "every_other", "perturbed"),
        ),
        task(
            "Square (CPU), 30 demonstrations",
            "the first of ten earlier retries that worked",
            study["explained"]["by_luck"],
            {"none": "none", "4_to_10": "4th to 10th", "2_to_3": "2nd or 3rd", "1": "1st"},
            ("itself", "every_second_plan", "every_plan"),
        ),
    ]


def learning(study: dict) -> dict:
    """How many failures are rescued within one to ten tries, when the policy tries again and when it explores."""
    within = study["practised_exploring"]["rescued_within"]
    return {
        way: [[round(within[str(tries)][way][end], 1) for end in ("value", "low", "high")] for tries in range(1, 11)]
        for way in ("own", "explored")
    }


def failures() -> list[dict]:
    """Three failures of the study: how often new tries from each measured moment succeed."""
    tries: dict = defaultdict(lambda: [0, 0])
    with (ROOT / "study/tables/middle_retries.csv").open() as file:
        for row in csv.DictReader(file):
            arm = {"fresh_noise_again": "fresh_noise"}.get(row["arm"], row["arm"])
            count = tries[row["task"], int(row["scene"]), arm, int(row["step"])]
            count[0] += int(row["successes"])
            count[1] += int(row["trials"])
    shown = [
        ("The grasp", "square", 21, 60, 400, "The hand closes on the nut. Left, the nut later hits the top of the peg and tips over. Right, one second of the grasp is changed, and the nut slides down. The mistake is made long before it is seen."),
        ("The peg", "square", 0, 180, 400, "The nut is already above the peg. Left, it comes down askew and jams. Right, one changed second is enough to let it slide down."),
        ("The hand-over", "transport", 4, 240, 700, "One arm takes the hammer, the other has to receive it. Left, the head sinks in the grip, the second hand comes too close, and the hammer falls. Right, one second of the first grasp is changed, and the hand-over works."),
    ]  # fmt: skip
    told = []
    for name, task, scene, step, horizon, about in shown:
        curves = {}
        for arm in ("fresh_noise", "one_chunk"):
            at = sorted(s for t, n, a, s in tries if (t, n, a) == (task, scene, arm))
            curves[arm] = [[s, *tries[task, scene, arm, s]] for s in at]
        told.append({"name": name, "video": f"{task}-{scene}", "step": step, "horizon": horizon, "curves": curves, "about": about})  # fmt: skip
    return told


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--simulate", type=int, metavar="CORES", help="first simulate the tries, on so many cores")
    parser.add_argument("--numbers-only", action="store_true", help="keep the tries that are on the page")
    chosen = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    study = json.loads((ROOT / "study/results.json").read_text())
    if not chosen.numbers_only:
        seed = nearest_to_the_average()
        if chosen.simulate:
            simulate(seed, chosen.simulate)
        (DATA / "tries.json").write_text(json.dumps(tries(seed), separators=(",", ":")) + "\n")
    page = {
        "exploring": exploring(study),
        "learning": learning(study),
        "ideas": ideas(study),
        "failures": failures(),
        "rounds": rounds(study),
    }
    (DATA / "study.json").write_text(json.dumps(page, separators=(",", ":")) + "\n")
    print(", ".join(f"{path.name} {path.stat().st_size / 1000:.0f} kB" for path in sorted(DATA.iterdir())))


if __name__ == "__main__":
    main()
