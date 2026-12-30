"""Write what the experiments on a CPU have found into study/tables, one row for each outcome.

python scripts/write_square_tables.py      # after improve_square.py, explain_square.py, practise_exploring.py and repair_square.py

cpu_tests.csv      each policy in each of the 300 new test scenes, one try
cpu_failures.csv   each failure of the first policy: how it was rescued, how the solutions differ, five more tries
cpu_scenes.csv     each policy in 100 of the test scenes, five more tries
cpu_plans.csv      how far ten plans for the same moment lie apart, in millimetres
cpu_explored.csv   practice by itself and practice with exploring: both policies in the 300 test scenes, two new tries
cpu_moments.csv    failed attempts, put back to each of their seconds: ten tries of the policy, and ten with one changed second
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS, TABLES = ROOT / "results" / "square", ROOT / "study" / "tables"
WAYS = {"itself": "itself", "every plan": "every_plan", "every second plan": "every_second_plan"}
POLICIES = ("before", "own", "shown")


def runs(name: str) -> list[dict]:
    """The saved results of one script, repetition by repetition."""
    return [json.loads(path.read_text()) for path in sorted(RESULTS.glob(f"{name}_*.json"))]


def tests() -> list[tuple]:
    header = ("repetition", "policy", "scene", "success")
    return [header] + [
        (run["seed"], policy, scene, success)
        for run in runs("seed")
        for policy in POLICIES
        for scene, success in enumerate(run["solved"][policy])
    ]


def failures() -> list[tuple]:
    """The lengths and grasps of the solutions are empty for the failures that no retry has rescued."""
    parts = [(what, whose) for what in ("steps", "grasps") for whose in ("own", "shown")]
    found = ("exploring_tries", "exploring_steps", "exploring_grasps")
    named = [f"{whose}_{what}" for what, whose in parts]
    rows = [("repetition", "failure", "tries", "explored", *named, *WAYS.values(), *found)]
    for run, again, exploring in zip(runs("seed"), runs("why"), runs("explored"), strict=True):
        if not (run["seed"] == again["seed"] == exploring["seed"]):
            raise ValueError(f"results are missing around repetition {run['seed']}")
        if not (run["tries"] == again["tries"] == exploring["tries"]["own"]):
            raise ValueError(f"the scripts saw different failures in repetition {run['seed']}")
        rescued = saved = 0
        for failure, (tries, others) in enumerate(zip(run["tries"], exploring["tries"]["explored"], strict=True)):
            solutions = [run[what][whose][rescued] if tries else "" for what, whose in parts]
            rescued += tries > 0
            more = [again["failures"][way][failure] for way in WAYS]
            steps, grasps = (exploring[what][saved] if others else "" for what in ("steps", "grasps"))
            saved += others > 0
            rows.append(
                (run["seed"], failure, tries, run["explored"][failure], *solutions, *more, others, steps, grasps)
            )
    return rows


def scenes() -> list[tuple]:
    header = ("repetition", "policy", "scene", "successes", "trials")
    return [header] + [
        (run["seed"], policy, scene, successes, 5)
        for run in runs("why")
        for policy in POLICIES
        for scene, successes in enumerate(run["scenes"][policy])
    ]


def plans() -> list[tuple]:
    rows = [("repetition", "policy", "at_the_start_of", "apart_mm")]
    for run, again in zip(runs("seed"), runs("why"), strict=True):
        for policy, name in (("before", "itself"), ("exploring", "exploring")):
            rows.append((run["seed"], policy, "failures", round(run["apart"][name], 4)))
        rows += [(run["seed"], policy, "test scenes", round(again["apart"][policy], 4)) for policy in POLICIES]
    return rows


def explored() -> list[tuple]:
    header = ("repetition", "policy", "scene", "successes", "trials")
    return [header] + [
        (run["seed"], policy, scene, successes, 2)
        for run in runs("explored")
        for policy in ("own", "explored")
        for scene, successes in enumerate(run["solved"][policy])
    ]


def moments() -> list[tuple]:
    header = ("repetition", "scene", "second", "alone", "changed")
    return [header] + [
        (run["seed"], scene, second, *counts)
        for run in runs("repair")
        for scene, alone, changed in zip(run["failed"], run["alone"], run["changed"], strict=True)
        for second, counts in enumerate(zip(alone, changed, strict=True))
    ]


if __name__ == "__main__":
    for table in (tests, failures, scenes, plans, explored, moments):
        path, rows = TABLES / f"cpu_{table.__name__}.csv", table()
        with open(path, "w", newline="", encoding="utf-8") as file:
            csv.writer(file, lineterminator="\n").writerows(rows)
        print(f"{path.name}: {len(rows) - 1} rows")
