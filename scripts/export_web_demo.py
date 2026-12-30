"""Write the data of the demo page: the policies of one training seed, its test scenes, and the numbers of the study.

    python scripts/export_web_demo.py            # about ten minutes on two cores

The policies are trained once more, and the script stops if they do not solve exactly the scenes that are on record in
results/nut (make those first, with nut_study.py). The page shows the seed whose numbers are nearest to the average of
all ten.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from failforward.nut import NutWorld
from nut_study import REPEAT, TEST, WAYS, practise

ROOT = Path(__file__).resolve().parents[1]
DATA, RESULTS = ROOT / "docs/demo/data", ROOT / "results/nut"
SEED = 17
# the first thing that happens on the page: a test scene, the random numbers with which it fails and is rescued later
OPENING = {"scene": 1, "fails": 3, "moment": 5, "works": 13}
SHOWN = {  # the policies on the page: how they learned, after how many rounds, and what the page calls them
    "base": ("own_failed", 0, "before"),
    "own_1": ("own_failed", 1, "round 1"),
    "own_2": ("own_failed", 2, "round 2"),
    "own_3": ("own_failed", 3, "round 3"),
    "shown_1": ("shown_failed", 1, "shown instead"),
}


def learn(job: tuple[str, int]) -> dict:
    """Practise once more, compare with the record, and return the weights of every round."""
    way, rounds = job
    torch.set_num_threads(1)
    kept: dict = {}
    result = practise(NutWorld(1), SEED, way, rounds, kept)["rounds"]
    record = json.loads((RESULTS / f"{way}_{SEED}.json").read_text())["rounds"]
    if [row["solved"] for row in result] != [row["solved"] for row in record[: rounds + 1]]:
        raise SystemExit(f"{way}: other results than on record in {RESULTS}")
    return {number: weights(policy) for number, policy in kept.items()}


def weights(policy) -> dict:
    """A policy as the browser reads it: all layers one after the other, as numbers of 16 bits."""
    net = policy.network
    layers = [net.enter, *(net_part for block in net.blocks for net_part in (block[0], block[1], block[3])), *net.leave]
    told, numbers = [], []
    for layer in layers:
        weight, bias = layer.weight.detach().numpy(), layer.bias.detach().numpy()
        kind = {"kind": "norm"} if weight.ndim == 1 else {"kind": "linear", "columns": weight.shape[1]}
        told.append({**kind, "rows": len(bias)})
        numbers += [weight.ravel(), bias.ravel()]
    scales = {"seen": policy.seen, "planned": policy.done}
    return {
        "layers": told,
        "bytes": np.concatenate(numbers).astype("<f2").tobytes(),
        **{name: [part.ravel().tolist() for part in pair] for name, pair in scales.items()},
    }


# ---------------------------------------------------------------------------------------- how often a scene is solved


def in_order(first: list[int], last: list[int]) -> list[int]:
    """The scenes from the hardest to the easiest, so that a change is seen as a shift."""
    return sorted(range(len(first)), key=lambda scene: (first[scene], last[scene]))


def small_task() -> dict:
    """The test scenes of the small task, for one seed, and what the average of all seeds says about each policy."""
    told = json.loads((ROOT / "docs/data/small_task.json").read_text())["practice"]
    policies = {}
    for key, (way, number, name) in SHOWN.items():
        row = told[way][number]
        solved = json.loads((RESULTS / f"{way}_{SEED}.json").read_text())["rounds"][number]["solved"]
        policies[key] = {
            "name": name,
            "solved": solved,
            "average": {name: row[name]["value"] for name in ("solved", "never", "always")},
        }
    # who solves the scenes of one round, and which scenes they are
    ways = {}
    for way in WAYS:
        solved = json.loads((RESULTS / f"{way}_{SEED}.json").read_text())["rounds"][1]["solved"]
        ways[way] = {"solved": solved, "average": told[way][1]["solved"]["value"]}
    order = in_order(policies["base"]["solved"], policies["own_3"]["solved"])
    return {"order": order, "policies": policies, "ways": ways}


def square_task() -> dict:
    """The same for RoboMimic's Square: the first training seed after practice, and what all seeds say."""
    counts: dict = defaultdict(dict)
    with (ROOT / "study/tables/square_tests.csv").open() as file:
        for row in csv.DictReader(file):
            if (row["epochs"], row["picked_by"], row["group"]) == ("350", "none", "1"):
                key = (row["policy"], row["demonstrations"], row["seed"])
                counts[key][int(row["scene"])] = int(row["successes"])
    shown = {
        "base": ("before", "base", "60"),
        "own_1": ("round 1", "round_1", "60"),
        "own_2": ("round 2", "round_2", "60"),
        "own_3": ("round 3", "round_3", "60"),
        "shown_1": ("240 more demonstrations", "base", "300"),
    }
    policies = {}
    for key, (name, policy, demonstrations) in shown.items():
        seeds = [np.array([by_scene[scene] for scene in range(TEST)]) for (p, d, _), by_scene in counts.items() if (p, d) == (policy, demonstrations)]  # fmt: skip
        average = {
            "solved": round(float(100 * np.mean(seeds) / REPEAT), 1),
            "never": round(float(100 * np.mean(np.array(seeds) == 0)), 1),
            "always": round(float(100 * np.mean(np.array(seeds) == REPEAT)), 1),
        }
        policies[key] = {"name": name, "solved": seeds[0].tolist(), "average": average}
    return {"order": in_order(policies["base"]["solved"], policies["own_3"]["solved"]), "policies": policies}


# ------------------------------------------------------------------------------------------------- the study in numbers


def ideas() -> list[dict]:
    """Every idea against the simplest thing one could do instead, in points of success."""
    study = json.loads((ROOT / "study/results.json").read_text())
    small = json.loads((ROOT / "docs/data/small_task.json").read_text())
    practice, rounds = small["practice"], study["practice"]["rounds"]
    again = small["look_back"]["again"]

    def row(name: str, task: str, number: dict, times: float = 1) -> dict:
        ends = sorted(round(times * number[end], 1) for end in ("low", "high"))
        return {"name": name, "task": task, "value": round(times * number["value"], 1), "ends": ends}

    return [
        {
            "title": "A rescue is a skill",
            "about": "A failure was saved by chance. Do the same again in the same place, and it works again. Somewhere else it is worth nothing.",
            "rows": [
                row("The same rescue in the same place", "Square", study["skill_or_luck"]["square"]["replay_gain"]),
                row("", "Transport", study["skill_or_luck"]["transport"]["replay_gain"]),
                row("", "small task", again["same_minus_fresh"]),
                row("The rescue of a similar failure", "Transport", study["transfer"]["borrowed_gain"]),
                row("", "small task", again["borrowed_minus_fresh"]),
            ],
        },
        {
            "title": "So let it practise",
            "about": "Try the failures again until they work, keep these episodes, learn from everything. Most of the gain comes in the first round.",
            "rows": [
                row("The first round", "Square", study["practice"]["plain"]["gain"]),
                row("", "Transport", study["first_loop"]["own_retries"]["gain"]),
                row("", "small task", practice["own_failed"][1]["gain"]),
                row("The second round", "Square, with a verifier", rounds["2"]["gain"]),
                row("", "small task", practice["own_failed"][2]["gain"]),
                row("The third round", "Square, with a verifier", rounds["3"]["gain"]),
                row("", "small task", practice["own_failed"][3]["gain"]),
            ],
        },
        {
            "title": "Cleverer practice: only exploration, and only early",
            "about": "Four ways to make more of a failure, each against plain retries. SOE's exploration helps while the robot has seen little, and harms later.",
            "rows": [
                row("Explore with SOE, after 20 demonstrations", "Square", study["reproduction"]["square"]["SOE_minus_DP"]),
                row("", "Transport", study["reproduction"]["transport"]["SOE_minus_DP"]),
                row("Explore with SOE, after 300: retries that work", "Transport", study["first_loop"]["retries"]["perturbed_gain"]),
                row("A learned verifier picks the actions of the retries", "Square", study["practice"]["plain"]["scorer_minus_plain"]),
                row("", "Transport", study["first_loop"]["teacher_minus_own"]),
                row("Learn also from the good parts of failed tries", "Square", study["value_credit"]["credit_1"]["minus_plain"]),
                row("Practise on failures, not on what it can do", "small task", small["own_failed_minus_own_solved"][0]),
            ],
        },
        {
            "title": "What it needs then is somebody who shows it",
            "about": "As many episodes, but from a demonstrator. On Square they come from people, and show other scenes.",
            "rows": [
                row("Shown instead of tried", "small task", small["shown_failed_minus_own_failed"][0]),
                row("", "Square, other scenes", study["surer"]["square"]["people_144_minus_round_1"]["success"]),
                row("Shown where it failed, not where it did well", "small task", small["shown_failed_minus_shown_solved"][0]),
            ],
        },
    ]  # fmt: skip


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
    parser.add_argument("--numbers-only", action="store_true", help="keep the policies that are there")
    chosen = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "study.json").write_text(json.dumps({"ideas": ideas(), "failures": failures()}) + "\n")
    file = DATA / "practice.json"
    if chosen.numbers_only:
        told = json.loads(file.read_text())
    else:
        rounds = {way: max(n for w, n, _ in SHOWN.values() if w == way) for way in WAYS if way in {w for w, _, _ in SHOWN.values()}}  # fmt: skip
        with ProcessPoolExecutor(len(rounds), multiprocessing.get_context("spawn")) as pool:
            learned = dict(zip(rounds, pool.map(learn, rounds.items())))
        told = {"policies": {}}
        for key, (way, number, _) in SHOWN.items():
            policy = learned[way][number]
            (DATA / f"{key}.bin").write_bytes(policy["bytes"])
            told["policies"][key] = {name: policy[name] for name in ("seen", "planned")}
            told["network"] = {"layers": policy["layers"], "width": policy["layers"][0]["rows"]}
        (DATA / "nut.xml").write_text((ROOT / "src/failforward/nut.xml").read_text())
    scenes = NutWorld(1).scenes(2_000, TEST)
    told |= {"seed": SEED, "scenes": scenes.tolist(), "opening": OPENING, "tasks": {"small": small_task(), "square": square_task()}}  # fmt: skip
    file.write_text(json.dumps(told) + "\n")
    print(", ".join(f"{path.name} {path.stat().st_size / 1000:.0f} kB" for path in sorted(DATA.iterdir())))


if __name__ == "__main__":
    main()
