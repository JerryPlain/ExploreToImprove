"""Write the data of the demo page: attempts to watch, the rounds of practice, and the numbers of the study.

    python scripts/export_web_demo.py                  # needs the results of practise_rounds.py and repair_square.py
    python scripts/export_web_demo.py --numbers-only   # keeps the attempts that are on the page

The page shows two things in 3-D. The first are ten attempts in each of the first 24 test scenes, before the first round
and after every round, from practise_rounds.py. The second are failures from repair_square.py: how often the policy still
succeeds from every second of the attempt, and what changes if it explores for one second there.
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
RUN = 1  # the repetition of practise_rounds.py that is shown
STEPS = 20  # actions in a second
EVERY = 2  # of the 20 moments in a second, every other one is kept
# whole numbers for joints (radians), fingers and nut (metres) and the nut's quaternion
UNITS = np.array([7_000] * 7 + [400_000] * 2 + [16_000] * 3 + [32_000] * 4)
REPEAT = 5  # tries on each test scene of the study
DEMONSTRATIONS = 60  # of the first policy on Square


# --------------------------------------------------------------------------------------------------- attempts to watch


def short(path: np.ndarray, won: bool) -> np.ndarray:
    """An attempt as whole numbers, ten rows for a second. One that succeeded ends when nothing moves any more."""
    if won:
        moves = np.abs(np.diff(path, axis=0)).max(axis=1) > 1e-6
        path = path[: np.flatnonzero(moves).max(initial=0) + 2]
    path = np.concatenate([path[:-1:EVERY], path[-1:]])
    turns = path[:, 12:]  # a quaternion and its negative are the same turn: no jumps between them
    turns *= np.cumprod(np.r_[1, np.where((turns[1:] * turns[:-1]).sum(1) < 0, -1, 1)])[:, None]
    return np.round(path * UNITS).astype("<i2")


def pack(name: str, paths: list[np.ndarray]) -> None:
    """One file with several attempts. The difference to the row before is small, and small numbers take little space."""
    steps = np.concatenate([np.diff(path, axis=0, prepend=np.zeros((1, 16), "<i2")) for path in paths])
    (DATA / name).write_bytes(gzip.compress(steps.T.astype("<i2").tobytes(), 9, mtime=0))


def attempts() -> dict:
    """Ten attempts in every scene that is shown, by the policy before the first round and after each round."""
    run, kept = json.loads((RESULTS / f"rounds_{RUN}.json").read_text()), np.load(RESULTS / f"rounds_{RUN}.npz")
    policies, paths = [], []
    for number, about in enumerate(run["rounds"]):
        solved = kept[f"solved_{number}"]
        flat = [short(path, won) for path, won in zip(kept[f"paths_{number}"], solved.ravel(), strict=True)]
        paths.append(flat)
        policies.append(
            {
                "name": f"Round {number}" if number else "Start",
                "episodes": about["episodes"],
                "solved": solved.astype(int).tolist(),
                "rows": np.array([len(path) for path in flat]).reshape(solved.shape).tolist(),
            }
        )
    scenes, tries = kept["solved_0"].shape
    for scene in range(scenes):
        pack(f"scene-{scene:02d}.bin.gz", [path for policy in paths for path in policy[scene * tries :][:tries]])
    count = np.array([[sum(scene) for scene in policy["solved"]] for policy in policies])  # (policies, scenes)
    order = sorted(range(scenes), key=lambda scene: (count[0, scene], *count[::-1, scene]))
    # it begins with the scene in which the last policy is most ahead of the first one
    first = max(order, key=lambda scene: (count[-1, scene] - count[0, scene], -scene))
    units = UNITS.tolist()
    return {
        "per_second": STEPS // EVERY,
        "tries": tries,
        "units": units,
        "order": order,
        "first": first,
        "policies": policies,
    }


# ---------------------------------------------------------------------------------------------- failures second by second

# failures of repair_square.py: the repetition, the test scene, and what happens in the attempt
REPAIRED = (
    (
        0,
        5,
        "Stuck on the peg",
        "The nut comes down on the edge of the peg and lies there at an angle. The robot keeps pushing until the nut tips over.",
    ),
    (
        0,
        2,
        "A poor grip",
        "The open hand pushes the nut askew and then grips it badly. Only four seconds later does it slip out of the fingers.",
    ),
    (
        0,
        43,
        "Turned too far",
        "The nut is turned by more than 20 degrees when it reaches the peg, so the hole does not fit. The robot carries it away again.",
    ),
)


def simulate_repairs(workers: int) -> None:
    """All tries of these failures once more. The same random numbers give the same tries as in repair_square.py."""
    import torch

    from explore_to_improve.square import SquareWorld
    from improve_square import poses
    from repair_square import SCENES, SECONDS, first_attempts, go_back

    world, kept = SquareWorld(workers), {}
    for seed in sorted({seed for seed, *_ in REPAIRED}):
        policies = torch.load(RESULTS / f"seed_{seed}.pt", weights_only=False)
        paths, _ = first_attempts(
            world, policies["before"], np.load(RESULTS / f"seed_{seed}.npz")["scenes"][:SCENES], seed
        )
        chosen = [scene for of, scene, *_ in REPAIRED if of == seed]
        for scene in chosen:
            kept[f"{seed}_{scene}_failed"] = poses(paths[[scene]])[0]
        for second in range(SECONDS):
            for way, (tried, solved) in go_back(world, policies, paths[chosen], chosen, second, seed).items():
                for scene, ten, won in zip(chosen, tried, solved, strict=True):
                    kept[f"{seed}_{scene}_{way}_{second}"] = poses(ten)[:, STEPS * second :]
                    kept[f"{seed}_{scene}_{way}_{second}_solved"] = won
    world.close()
    np.savez_compressed(RESULTS / "repairs_shown.npz", **kept)


def repairs() -> dict:
    """The failures that the page shows, with ten tries from each of their seconds, without and with a changed second."""
    from explore_to_improve.rescue import point_of_no_return
    from repair_square import LEAST, SECONDS, TRIES

    kept, failures = np.load(RESULTS / "repairs_shown.npz"), []
    for number, (seed, scene, name, about) in enumerate(REPAIRED):
        paths = [short(kept[f"{seed}_{scene}_failed"], won=False)]
        solved, rows = {}, {"failed": len(paths[0])}
        for way in ("alone", "changed"):
            solved[way], rows[way] = [], []
            for second in range(SECONDS):
                won = kept[f"{seed}_{scene}_{way}_{second}_solved"]
                ten = [
                    short(path, good) for path, good in zip(kept[f"{seed}_{scene}_{way}_{second}"], won, strict=True)
                ]
                paths += ten
                solved[way].append(won.astype(int).tolist())
                rows[way].append([len(path) for path in ten])
        worked = {way: [sum(ten) for ten in solved[way]] for way in solved}
        lost = int(point_of_no_return(np.array([worked["alone"]]), LEAST)[0])
        pack(f"repair-{number}.bin.gz", paths)
        failures.append({"name": name, "about": about, "file": f"repair-{number}.bin.gz", "second": lost, **worked, "solved": solved, "rows": rows})  # fmt: skip
    return {
        "per_second": STEPS // EVERY,
        "seconds": SECONDS,
        "tries": TRIES,
        "units": UNITS.tolist(),
        "failures": failures,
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
            "start": ("base", "60"),
            "round 1": ("round_1", "60"),
            "round 2": ("round_2", "60"),
            "round 3": ("round_3", "60"),
        },
        "transport": {"start": ("base", "300"), "round 1": ("own_retries", "300")},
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
        tasks[task] = {"order": in_order(policies["start"]["solved"], last["solved"]), "policies": policies}
    return tasks


# ------------------------------------------------------------------------------------------------ the study in numbers


def ideas(study: dict) -> list[dict]:
    """All comparisons: each idea against the simplest alternative."""
    practised, explored, retries = study["practice"], study["reproduction"], study["exploring"]
    middle, luck, why = study["saved_from_the_middle"], study["skill_or_luck"], study["explained"]
    hardest, better = retries["by_luck"]["0_to_3"], study["practised_exploring"]["success"]["explored_minus_own"]

    def row(name: str, against: str, task: str, number: dict) -> dict:
        ends = [round(number[end], 1) for end in ("low", "high")]
        return {"name": name, "against": against, "task": task, "value": round(number["value"], 1), "ends": ends}

    plain, new = "plain retries", "new noise"
    return [
        {
            "title": "Retrying",
            "about": "Each failure is retried from its start, up to ten or twenty times. The retries that work join the training data.",
            "rows": [
                row("One round of plain retries", "the policy before", "Square", practised["plain"]["gain"]),
                row("", "", "Transport", study["first_loop"]["own_retries"]["gain"]),
                row("The second round", "the first", "Square", practised["rounds"]["2"]["gain"]),
                row("The third round", "the second", "Square", practised["rounds"]["3"]["gain"]),
            ],
        },
        {
            "title": "Exploring",
            "about": "SOE adds noise to the features from which the policy plans its motion.",
            "rows": [
                row("One round with SOE, after 20 demonstrations", plain, "Square", explored["square"]["SOE_minus_DP"]),
                row("", "", "Transport", explored["transport"]["SOE_minus_DP"]),
                row("Retries with SOE in every step", plain, "Transport", retries["perturbed"]["gain"]),
                row("Retries with SOE in every other step", plain, "Transport", retries["every_other"]["gain"]),
                row("The same, only in the hardest scenes", plain, "Transport", hardest["every_other_minus_policy"]),
                row("", "", "Square (CPU)", why["hard"]["every_second_plan_minus_itself"]),
                row("One round with SOE in every other step", plain, "Square (CPU)", better),
            ],
        },
        {
            "title": "Our idea: changing one second",
            "about": "Back to the middle of a failure, one second of exploration, then the policy alone.",
            "rows": [
                row("One changed second", "the policy alone from there", "Square", middle["square"]["one_chunk_gain_checked"]),
                row("", "", "Transport", middle["transport"]["one_chunk_gain_checked"]),
            ],
        },
        {
            "title": "Three ideas from other papers",
            "about": "A rescue stored as a skill, motions chosen by a verifier, and credit for the good parts of failures.",
            "rows": [
                row("The noise of a rescue, in the same state", new, "Square", luck["square"]["same_latent_noise_gain"]),
                row("", "", "Transport", luck["transport"]["same_latent_noise_gain"]),
                row("The same noise in another failure", new, "Transport", study["transfer"]["borrowed_gain"]),
                row("Training on retries with a verifier", plain, "Square", practised["plain"]["scorer_minus_plain"]),
                row("", "", "Transport", study["first_loop"]["teacher_minus_own"]),
                row("The verifier while the robot acts", "the policy alone", "Square", practised["picking"]["60"]),
                row("", "", "Transport", study["picking"]["gain"]),
                row("Training also on good parts of failures", plain, "Square", study["value_credit"]["credit_1"]["minus_plain"]),
            ],
        },
    ]  # fmt: skip


def loop(study: dict) -> dict:
    """The training data and the success rate from round to round on Square."""
    after, episodes = study["practice"]["rounds"], [DEMONSTRATIONS]
    for number in range(3):
        episodes.append(episodes[-1] + round(after[str(number)]["rescued"]["value"]))
    return {"episodes": episodes, "success": [round(after[str(number)]["success"]["value"], 1) for number in range(4)]}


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


def tried(study: dict) -> dict:
    """Three ideas from other papers that did not help: the results, and the numbers that explain them."""
    stored, transfer, credit = study["skill_or_luck"]["transport"], study["transfer"], study["value_credit"]
    first, practised, chosen = study["first_loop"], study["practice"], study["scorer_and_motion"]["chosen"]

    def numbers(*told: dict) -> list[list[float]]:
        return [[round(number[end], 1) for end in ("value", "low", "high")] for number in told]

    groups = [transfer["by_distance"][name] for name in ("alike", "near", "far", "very_far")]
    with (ROOT / "study/tables/value_example.csv").open() as file:
        parts = [(round(float(row["value"]), 3), int(row["good_credit_1"])) for row in csv.DictReader(file)]
    failed, lost = credit["credit_1"]["good_from_failures"]["value"], credit["lost"]["of_good"]["value"]
    return {
        "memory": {
            "same": numbers(stored["fresh_perturbation"], stored["same_latent_noise"]),
            "other": numbers(transfer["fresh_there"], transfer["borrowed"]),
            "fresh": numbers(*(group["fresh"] for group in groups)),
            "borrowed": numbers(*(group["borrowed"] for group in groups)),
        },
        "verifier": {
            "retries": numbers(first["retries"]["policy"], first["retries"]["teacher"]),
            "transport": numbers(first["own_retries"]["success"], first["teacher_retries"]["success"]),
            "square": numbers(practised["plain"]["success"], practised["rounds"]["1"]["success"]),
            "best": numbers(chosen["policy"]["worked"]["best"], chosen["teacher"]["worked"]["best"]),
            "solved": {
                way: round(first["solved"][way]["value"]) for way in ("both", "only_teacher", "only_policy", "neither")
            },
        },
        "credit": {
            "success": numbers(practised["plain"]["success"], credit["credit_1"]["success"], credit["credit_2"]["success"]),
            "marks": [round(100 - failed, 1), round(failed - lost, 1), round(lost, 1)],
            "seconds": 0.4,
            "parts": parts,
        },
    }  # fmt: skip


def learning(study: dict) -> dict:
    """How many failures are rescued within one to ten tries, when the policy tries again and when it explores."""
    within = study["practised_exploring"]["rescued_within"]
    return {
        way: [[round(within[str(tries)][way][end], 1) for end in ("value", "low", "high")] for tries in range(1, 11)]
        for way in ("own", "explored")
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--simulate", type=int, metavar="CORES", help="first repeat the tries of the failures that are shown"
    )
    parser.add_argument("--numbers-only", action="store_true", help="keep the attempts that are on the page")
    chosen = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    if chosen.simulate:
        simulate_repairs(chosen.simulate)
    files = {}
    if not chosen.numbers_only:
        files = {"tries": attempts(), "repairs": repairs()}
    study = json.loads((ROOT / "study/results.json").read_text())
    files["study"] = {
        "loop": loop(study),
        "exploring": exploring(study),
        "learning": learning(study),
        "tried": tried(study),
        "ideas": ideas(study),
        "rounds": rounds(study),
    }
    for name, what in files.items():
        (DATA / f"{name}.json").write_text(json.dumps(what, separators=(",", ":")) + "\n")
    print(", ".join(f"{path.name} {path.stat().st_size / 1000:.0f} kB" for path in sorted(DATA.iterdir())))


if __name__ == "__main__":
    main()
