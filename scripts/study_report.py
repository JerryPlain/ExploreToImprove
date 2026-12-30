"""Recompute every headline number of the study from the tables in study/tables.

    python scripts/study_report.py

Prints one line per number (what it is, its value with a 95 % interval, the table it comes from) and writes
the same numbers to study/results.json. Needs numpy and nothing else. study/README.md explains the tables.

The intervals:
    bootstrap   the scenes (or the failed episodes) are drawn again with replacement, 10,000 times. All attempts
                on one scene stay together, and two policies are always compared scene by scene.
    Wilson      for a share of failed episodes, and for the pooled attempts of the first question.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Container
from functools import cache
from math import comb, copysign
from pathlib import Path
from typing import NamedTuple

import numpy as np

STUDY = Path(__file__).resolve().parents[1] / "study"
RESAMPLES, SEED = 10_000, 0
NEAR = 1.480  # moments closer than this count as alike; fixed before the borrowed rescues were tried
TASKS = ("square", "transport")
EPOCHS = range(50, 351, 50)

Table = dict[str, np.ndarray]
Moment = tuple[int, int]  # scene and step


class Estimate(NamedTuple):
    """A number with its 95 % interval; a plain count has none."""

    value: float
    low: float | None = None
    high: float | None = None

    def times(self, factor: float) -> Estimate:
        """The same number in another unit, for example a share in percent."""
        return Estimate(*(None if x is None else factor * x for x in self))


class Report:
    """Collects the numbers, as lines to print and as a tree for the JSON file."""

    def __init__(self) -> None:
        self.tree: dict[str, dict] = {}
        self.lines: list[str] = []
        self.numbers = 0
        self.topic = ""

    def section(self, topic: str, title: str) -> None:
        """Start a new topic: its key in the JSON file and its heading in the printout."""
        self.topic = topic
        self.tree[topic] = {"title": title}
        self.lines += ["", title]

    def add(self, key: str, what: str, number: Estimate | float, unit: str, table: str) -> None:
        """Add one number to the current topic; dots in ``key`` separate the levels of the JSON file."""
        number = number if isinstance(number, Estimate) else Estimate(float(number))
        leaf = {"what": what, "value": round(number.value, 4), "unit": unit, "table": table}
        if number.low is not None and number.high is not None:
            leaf |= {"low": round(number.low, 4), "high": round(number.high, 4)}
        *path, last = key.split(".")
        node = self.tree[self.topic]
        for name in path:
            node = node.setdefault(name, {})
        if last in node:
            raise ValueError(f"{self.topic}.{key} was added twice")
        node[last] = leaf
        self.numbers += 1
        self.lines.append(f"  {what:<83} {as_text(number, unit):<30} {table}")


def as_text(number: Estimate, unit: str) -> str:
    """The number with its unit and interval; halves are rounded away from zero."""
    formats = {"%": ".1f", "points": "+.1f", "steps of error": "+.1f", "AUC": ".3f", "mm": ".2f"}
    whole = float(number.value).is_integer() and unit != "%"
    form = formats.get(unit, ",.0f" if whole or unit == "steps" else ".1f")
    value, *interval = (f"{x + copysign(1e-9, x):{form}}" for x in number if x is not None)
    unit = {"AUC": "", "steps of error": " steps"}.get(unit, f" {unit}")
    return value + unit.rstrip() + (f" [{', '.join(interval)}]" if interval else "")


# --------------------------------------------------------------------------------------- tables and statistics


@cache
def read(name: str) -> Table:
    """One table of study/tables as columns of whole numbers, decimals (empty means nan) or words."""
    with open(STUDY / "tables" / name, newline="", encoding="utf-8") as file:
        header, *rows = csv.reader(file)
    return {column: as_array(values) for column, values in zip(header, zip(*rows, strict=True), strict=True)}


def as_array(words: tuple[str, ...]) -> np.ndarray:
    """A column of text as whole numbers if possible, else as decimals, else unchanged."""
    column = np.array(words)
    for text, kind in ((column, np.int64), (np.where(column == "", "nan", column), np.float64)):
        try:
            return text.astype(kind)
        except ValueError:
            continue
    return column


def pick(rows: Table, **wanted: object) -> Table:
    """The rows in which every named column has the wanted value (a tuple means: one of these)."""
    keep = np.ones(len(next(iter(rows.values()))), dtype=bool)
    for column, value in wanted.items():
        keep &= np.isin(rows[column], value if isinstance(value, tuple) else (value,))
    return where(rows, keep)


def where(rows: Table, keep: np.ndarray) -> Table:
    """The rows marked in ``keep``."""
    return {column: values[keep] for column, values in rows.items()}


def at_moments(rows: Table, moments: Container[Moment]) -> Table:
    """The rows that belong to one of the moments."""
    return where(rows, np.array([moment in moments for moment in moments_of(rows)]))


def moments_of(rows: Table) -> list[Moment]:
    """Scene and step of every row."""
    return list(zip(rows["scene"].tolist(), rows["step"].tolist(), strict=True))


def wilson(successes: float, trials: float, z: float = 1.96) -> Estimate:
    """A share with its Wilson interval."""
    share, spread = successes / trials, z * z / trials
    centre = (share + spread / 2) / (1 + spread)
    half = z * np.sqrt(share * (1 - share) / trials + spread / (4 * trials)) / (1 + spread)
    return Estimate(share, float(centre - half), float(centre + half))


def resampled_means(values: np.ndarray) -> np.ndarray:
    """Means of 10,000 samples drawn from the rows of ``values`` with replacement, in blocks to save memory."""
    rng, count = np.random.default_rng(SEED), len(values)
    block = max(1, min(RESAMPLES, 2_000_000 // count))
    sizes = [min(block, RESAMPLES - done) for done in range(0, RESAMPLES, block)]
    return np.concatenate([values[rng.integers(count, size=(size, count))].mean(axis=1) for size in sizes])


def middle_95(samples: np.ndarray) -> tuple[float, float]:
    """The range that holds the middle 95 % of the samples."""
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(low), float(high)


def bootstrap_mean(values: np.ndarray) -> Estimate:
    """Mean of one value per scene (or per failed episode), with the interval from drawing them again."""
    values = values.astype(float)
    return Estimate(float(values.mean()), *middle_95(resampled_means(values)))


def bootstrap_ratio(top: np.ndarray, bottom: np.ndarray) -> Estimate:
    """Sum of ``top`` over sum of ``bottom``, with one entry per scene, drawing the scenes again."""
    means = resampled_means(np.stack([top, bottom], axis=1).astype(float))
    return Estimate(float(top.sum() / bottom.sum()), *middle_95(means[:, 0] / means[:, 1]))


def scene_sums(rows: Table, values: np.ndarray) -> np.ndarray:
    """Sum of ``values`` over the rows of every scene, in the order of the scenes."""
    return np.bincount(np.unique(rows["scene"], return_inverse=True)[1], values)


def scene_rates(rows: Table) -> np.ndarray:
    """Success rate on every scene, all its episodes (repeats and training seeds) together."""
    return scene_sums(rows, rows["successes"]) / scene_sums(rows, rows["trials"])


def success(rows: Table) -> Estimate:
    """Success rate of all rows together, in percent."""
    return bootstrap_ratio(scene_sums(rows, rows["successes"]), scene_sums(rows, rows["trials"])).times(100)


def gain(rows: Table, reference: Table) -> Estimate:
    """Success rate of ``rows`` minus that of ``reference`` in points, compared scene by scene."""
    if not np.array_equal(np.unique(rows["scene"]), np.unique(reference["scene"])):
        raise ValueError("the two sides cover different scenes")
    return bootstrap_mean(scene_rates(rows) - scene_rates(reference)).times(100)


def moment_rates(rows: Table) -> dict[Moment, float]:
    """Success rate at every moment, all attempts there together, in the order of scene and step."""
    sums: dict[Moment, list[int]] = {}
    for moment, good, trials in zip(moments_of(rows), rows["successes"], rows["trials"], strict=True):
        total = sums.setdefault(moment, [0, 0])
        total[0] += good
        total[1] += trials
    return {moment: sums[moment][0] / sums[moment][1] for moment in sorted(sums)}


def moment_gain(rows: Table, reference: Table) -> Estimate:
    """Difference between two ways to retry at the same moments, in points.

    It is averaged over the moments of a failed episode first and over the episodes second, so that every
    failed episode counts once.
    """
    ours, theirs = moment_rates(rows), moment_rates(reference)
    differences: dict[int, list[float]] = {}
    for moment, rate in ours.items():
        if moment in theirs:
            differences.setdefault(moment[0], []).append(rate - theirs[moment])
    return bootstrap_mean(np.array([np.mean(values) for values in differences.values()])).times(100)


def auc(scores: np.ndarray, good: np.ndarray) -> float:
    """Chance that a random success has a higher score than a random failure (equal scores count half)."""
    difference = scores[good][:, None] - scores[~good][None, :]
    return float(((difference > 0) + 0.5 * (difference == 0)).mean())


# ------------------------------------------------------------------------------------------------ the questions


def reproduction(report: Report) -> None:
    """The published methods, trained and tested again."""
    report.section("reproduction", "Do the published methods work here? (4 training seeds, 200 test scenes)")
    table = "reproduction.csv"
    for task in TASKS:
        rows = pick(read(table), task=task)
        before = {method: pick(rows, method=method, round=0) for method in ("SOE", "DP")}
        before["SIME"] = before["DP"]  # SIME starts from the plain diffusion policy
        after = {method: pick(rows, method=method, round=1) for method in ("SOE", "SIME", "DP")}
        for method, later in after.items():
            name, key = f"{task.capitalize()}, {method}", f"{task}.{method}"
            report.add(f"{key}.before", f"{name}: success before", success(before[method]), "%", table)
            report.add(f"{key}.after", f"{name}: success after one round", success(later), "%", table)
            report.add(f"{key}.gain", f"{name}: gain", gain(later, before[method]), "points", table)
        difference, text = gain(after["SOE"], after["DP"]), f"{task.capitalize()}: SOE minus DP after one round"
        report.add(f"{task}.SOE_minus_DP", text, difference, "points", table)


def saved_from_the_middle(report: Report) -> None:
    """Question 1: retries that start in the middle of a failed episode."""
    report.section("saved_from_the_middle", "1. Can a failed attempt still be saved from its middle?")
    table = "middle_retries.csv"
    ways = {"fresh_noise": "fresh noise", "one_chunk": "one perturbed chunk", "to_the_end": "perturbed to the end"}
    places = {"start": "from step 0", "before": "just before the point of no return", "after": "after that point"}
    for task in TASKS:
        name = task.capitalize()
        point = pick(read("failures.csv"), task=task)["point_of_no_return"]
        retries = pick(read(table), task=task)
        later = pick(retries, position=("before", "after"))
        perturbed = pick(later, arm=("one_chunk", "to_the_end"))
        saved = int((scene_sums(perturbed, perturbed["successes"]) > 0).sum())
        midway = point[point > 0]
        of_all = f"of {len(point)}"

        report.add(f"{task}.saved", f"{name}: failures saved by a perturbation after step 0", saved, of_all, table)
        share = wilson(saved, len(point)).times(100)
        report.add(f"{task}.saved_share", f"{name}: the same as a share", share, "%", table)
        for way, baseline, key, remark in (
            ("one_chunk", "fresh_noise", "one_chunk_gain", ""),
            ("one_chunk", "fresh_noise_again", "one_chunk_gain_checked", " (measured again)"),
            ("to_the_end", "fresh_noise", "to_the_end_gain", ""),
        ):
            difference = moment_gain(pick(later, arm=way), pick(later, arm=baseline))
            report.add(f"{task}.{key}", f"{name}: {ways[way]} minus fresh noise{remark}", difference, "points", table)

        source = "failures.csv"
        report.add(f"{task}.lost_at_step_0", f"{name}: lost from step 0", len(point) - len(midway), of_all, source)
        report.add(f"{task}.lost_midway", f"{name}: lost midway", len(midway), of_all, source)
        share = wilson(len(midway), len(point)).times(100)
        report.add(f"{task}.lost_midway_share", f"{name}: the same as a share", share, "%", source)
        median = float(np.median(midway))
        report.add(f"{task}.median_point", f"{name}: their median point of no return", median, "steps", source)
        for place, place_text in places.items():
            for way, way_text in ways.items():
                rows = pick(retries, position=place, arm=way)
                share = wilson(rows["successes"].sum(), rows["trials"].sum()).times(100)
                report.add(f"{task}.{place}.{way}", f"{name}: {way_text}, {place_text}", share, "%", table)


def skill_or_luck(report: Report) -> None:
    """Question 2: a successful perturbation, tried again in the state it came from."""
    report.section("skill_or_luck", "2. Skill or luck? A stored rescue, tried again in the same state")
    table = "stored_rescues.csv"
    ways = {
        "replay": "stored actions replayed",
        "same_latent_noise": "same latent noise, new sampling",
        "fresh_perturbation": "a fresh perturbation",
    }
    for task in TASKS:
        name, rows = task.capitalize(), pick(read(table), task=task)
        moments = moment_rates(rows).keys()
        failures = len({scene for scene, _ in moments})
        report.add(f"{task}.failures", f"{name}: failed episodes with a stored rescue", failures, "", table)
        report.add(f"{task}.moments", f"{name}: moments with a stored rescue", len(moments), "", table)
        for way, text in ways.items():
            report.add(f"{task}.{way}", f"{name}: {text}", success(pick(rows, arm=way)), "%", table)
        alone = at_moments(pick(read("middle_retries.csv"), task=task, arm="fresh_noise_again"), moments)
        text = f"{name}: the policy alone at the same moments"
        report.add(f"{task}.policy_alone", text, success(alone), "%", "middle_retries.csv")
        for way in ("replay", "same_latent_noise"):
            difference = moment_gain(pick(rows, arm=way), pick(rows, arm="fresh_perturbation"))
            text = f"{name}: {ways[way]}, minus a fresh perturbation"
            report.add(f"{task}.{way}_gain", text, difference, "points", table)


def transfer(report: Report) -> None:
    """Question 3: a rescue borrowed from a similar moment of another failed episode."""
    report.section("transfer", "3. Does a rescue transfer to another failure? (Transport)")
    table, stored = "borrowed_rescues.csv", pick(read("stored_rescues.csv"), task="transport")
    fresh, own = pick(stored, arm="fresh_perturbation"), pick(stored, arm="same_latent_noise")
    everywhere = read(table)
    near = where(everywhere, everywhere["distance"] < NEAR)
    report.add("moments", "moments with a similar moment in another failure", len(near["scene"]), "", table)
    report.add("failures", "failed episodes they belong to", len(np.unique(near["scene"])), "", table)
    text = "borrowed rescue minus a fresh perturbation"
    report.add("borrowed_gain", text, moment_gain(near, fresh), "points", table)
    report.add("borrowed_gain_everywhere", f"{text}, all 120 moments", moment_gain(everywhere, fresh), "points", table)
    difference = moment_gain(at_moments(own, moments_of(near)), fresh)
    text = "the failure's own rescue minus a fresh perturbation, at the similar moments"
    report.add("own_gain", text, difference, "points", "stored_rescues.csv")


def which_rescue(report: Report) -> None:
    """Question 4: scoring perturbations before they are tried."""
    title = "4. Can one predict which perturbation will work? (Transport; an AUC of 0.5 is guessing)"
    report.section("which_rescue", title)
    table, rows = "rescue_scores.csv", read("rescue_scores.csv")
    good = rows["success"] == 1
    groups: dict[Moment, list[int]] = {}
    for row, moment in enumerate(moments_of(rows)):
        groups.setdefault(moment, []).append(row)
    report.add("attempts", "attempts recorded for this question", attempts_behind_the_scorers(), "", "four tables")
    report.add("states", "states they start from", len(groups), "", table)
    groups = {moment: group for moment, group in sorted(groups.items()) if 0 < good[group].sum() < len(group)}
    report.add("states_with_both", "states with both successes and failures", len(groups), "", table)
    scorers = {
        "score_a": "scorer A",
        "score_b": "scorer B",
        "score_a_ranking": "scorer A, trained to rank",
        "score_b_ranking": "scorer B, trained to rank",
        "score_a_shuffled": "scorer A, trained on shuffled outcomes",
        "score_b_shuffled": "scorer B, trained on shuffled outcomes",
    }
    for column, text in scorers.items():
        areas: dict[int, list[float]] = {}
        for (scene, _), group in groups.items():
            areas.setdefault(scene, []).append(auc(rows[column][group], good[group]))
        number = bootstrap_mean(np.array([np.mean(values) for values in areas.values()]))
        report.add(column, f"{text}: AUC within a state", number, "AUC", table)
    for way, text in (("same_latent_noise", "the latent noise"), ("replay", "the actions")):
        text = f"the best possible scorer that sees {text}"
        report.add(f"ceiling_{way}", text, ceiling(way), "AUC", "stored_rescues.csv")


def attempts_behind_the_scorers() -> int:
    """All Transport attempts that start in the states of question 4: the first retries and the later repeats."""
    middle = pick(read("middle_retries.csv"), task="transport", arm=("fresh_noise", "fresh_noise_again", "one_chunk"))
    stored = pick(read("stored_rescues.csv"), task="transport")
    others = pick(read("rescue_scores.csv"), kind="borrowed_other")
    trials = (middle["trials"], stored["trials"], read("borrowed_rescues.csv")["trials"])
    return int(sum(column.sum() for column in trials)) + len(others["kind"])


def ceiling(way: str) -> Estimate:
    """AUC within a state of a scorer that knows the true success rate of every candidate.

    A rescue was stored because it had worked once. How much more often it works again than a fresh perturbation
    tells how much the true rates of the candidates in one state differ: with m the rate of fresh perturbations
    and r the rate of the stored ones, their variance is m (r - m). It is taken as a share of m (1 - m), pooled
    over the states, and true rates are then drawn from beta distributions with this variance.
    """
    stored = pick(read("stored_rescues.csv"), task="transport")
    again, fresh = moment_rates(pick(stored, arm=way)), pick(stored, arm="fresh_perturbation")
    mean, trials, repeat = np.array(list(moment_rates(fresh).values())), fresh["trials"], np.array(list(again.values()))
    square_of_mean = mean**2 - mean * (1 - mean) / (trials - 1)  # without the bias from measuring the mean
    top, bottom = mean * repeat - square_of_mean, mean - square_of_mean
    share = bootstrap_ratio(scene_sums(fresh, top), scene_sums(fresh, bottom))
    return Estimate(*(perfect_scorer(mean, x) for x in share))


def perfect_scorer(means: np.ndarray, share: float, candidates: int = 16, repeats: int = 200) -> float:
    """Average AUC of the true rates themselves, when every candidate is tried once."""
    rng, means = np.random.default_rng(SEED), means[(means > 0) & (means < 1), None]
    width = 1 / share - 1
    rates = rng.beta(means * width, (1 - means) * width, size=(repeats, len(means), candidates))
    good = rng.random(rates.shape) < rates
    pairs = good[..., :, None] & ~good[..., None, :]
    left, right = rates[..., :, None], rates[..., None, :]
    won = (((left > right) + 0.5 * (left == right)) * pairs).sum(axis=(-1, -2))
    count = pairs.sum(axis=(-1, -2))
    return float((won[count > 0] / count[count > 0]).mean())


def when_to_step_in(report: Report) -> None:
    """Question 5: guessing the point of no return of a failure that was not used for training."""
    report.section("when_to_step_in", "5. Can one predict when to step in? (Transport)")
    table, rows = "guessed_steps.csv", read("guessed_steps.csv")
    guesses = {
        "time": ("guess_from_time", "the clock alone"),
        "learned": ("guess_learned", "the learned model"),
        "true_state": ("guess_from_true_state", "a model given the simulator state"),
    }
    point = rows["point_of_no_return"]
    error = {key: np.abs(rows[column] - point) for key, (column, _) in guesses.items()}
    for key, (_, text) in guesses.items():
        report.add(f"{key}.error", f"average error of {text}", bootstrap_mean(error[key]), "steps", table)
    for key in ("learned", "true_state"):
        difference = bootstrap_mean(error[key] - error["time"])
        text = f"error of {guesses[key][1]} minus that of the clock"
        report.add(f"{key}.error_minus_time", text, difference, "steps of error", table)
    lost_from = dict(zip(rows["scene"].tolist(), point.tolist(), strict=True))
    measured = pick(read("measured.csv"), task="transport")
    past = np.array([step >= lost_from[scene] for scene, step in moments_of(measured)])
    clock = auc(measured["step"], past)
    report.add("time.auc", "is a step past the point? the clock alone", clock, "AUC", "measured.csv")
    copied = pick(read("quoted.csv"), number="auc_past_the_point_of_no_return")["value"]
    for key, value in zip(("learned", "true_state"), copied, strict=True):
        text = f"is a step past the point? {guesses[key][1]} (copied, not recomputed)"
        report.add(f"{key}.auc", text, value, "AUC", "quoted.csv")


def picking(report: Report) -> None:
    """Questions 6 and 7: a learned scorer picks one of ten candidates at every decision."""
    title = "6/7. Does picking among several candidates with a learned scorer help? (Transport, images)"
    report.section("picking", title)
    table = "transport_tests.csv"
    base, picked = (pick(read(table), policy=name) for name in ("base", "picked"))
    report.add("base", "the policy alone", success(base), "%", table)
    report.add("picked", "the scorer picks 1 of 10 candidates", success(picked), "%", table)
    report.add("gain", "gain from picking", gain(picked, base), "points", table)
    table = "candidate_spread.csv"
    for count in (300, 20):
        states = pick(read(table), task="transport", policy=f"base_{count}_demonstrations")
        for key, text in (("own", "the policy's own candidates"), ("perturbed", "SOE's candidates")):
            distance = float(np.median(states[f"{key}_mm"]))
            text = f"spread of {text}, {count} demonstrations"
            report.add(f"spread_{count}.{key}", text, distance, "mm", table)


def first_loop(report: Report) -> None:
    """Question 8: retry the failures and add the successful retries to the training data."""
    report.section("first_loop", "8. First closed loop: retry the failures, learn from the rescues (Transport, images)")
    table = "transport_retries.csv"
    texts = {"policy": "the policy alone", "perturbed": "SOE's perturbation", "teacher": "policy and scorer"}
    arm = {name: pick(read(table), arm=name) for name in texts}
    count = len(arm["policy"]["scene"])
    report.add("failures", "failures among 300 practice scenes, each retried 10 times", count, "", table)
    for name, text in texts.items():
        report.add(f"retries.{name}", f"successful retries, {text}", success(arm[name]), "%", table)
    for name in ("teacher", "perturbed"):
        text = f"successful retries, {texts[name]} minus the policy alone"
        report.add(f"retries.{name}_gain", text, gain(arm[name], arm["policy"]), "points", table)
    only = (arm["policy"]["successes"] == 0) & (arm["teacher"]["successes"] > 0)
    report.add("only_teacher", "failures rescued by policy and scorer only", int(only.sum()), f"of {count}", table)

    retries, table = table, "transport_tests.csv"
    names = ("base", "picked", "teacher_retries", "own_retries", "teacher_retries_328")
    base, picked, teacher, own, fewer = (pick(read(table), policy=name) for name in names)
    report.add("base", "the policy before", success(base), "%", table)
    for name, who, text, rows in (
        ("teacher_retries", "teacher", "trained on the rescues of policy and scorer", teacher),
        ("own_retries", "policy", "trained on the policy's own rescues", own),
    ):
        episodes = int(arm[who]["successes_first_5"].sum())
        report.add(f"{name}.episodes", f"{text}: episodes added", episodes, "", retries)
        report.add(f"{name}.success", f"{text}: test success", success(rows), "%", table)
        report.add(f"{name}.gain", f"{text}: gain", gain(rows, base), "points", table)
    report.add("teacher_minus_own", "the first minus the second", gain(teacher, own), "points", table)
    report.add("equal_amount.success", "the first with only 328 episodes: test success", success(fewer), "%", table)
    text = "equal amounts: the first minus the second"
    report.add("equal_amount.teacher_minus_own", text, gain(fewer, own), "points", table)
    text = "the retrained policy alone minus the old one with its scorer"
    report.add("student_minus_picking", text, gain(teacher, picked), "points", table)


def square(**wanted: object) -> Table:
    """Test episodes on Square: 60 demonstrations, 350 epochs, no scorer, first group, unless asked otherwise."""
    usual = {"demonstrations": 60, "epochs": 350, "picked_by": "none", "group": 1}
    return pick(read("square_tests.csv"), **(usual | wanted))


def practice(report: Report) -> None:
    """Experiment 12: three rounds of practice after 60 demonstrations."""
    report.section("practice", "12. Rounds of practice (Square, low-dimensional, 60 demonstrations, 3 training seeds)")
    practice_start(report)
    practice_retries(report)
    practice_rounds(report)
    practice_difficulty(report)
    practice_without_scorer(report)


def practice_start(report: Report) -> None:
    """The policies before any practice, and what picking adds to them."""
    table = "square_tests.csv"
    for count in (60, 144, 300):
        base = square(policy="base", demonstrations=count)
        picked = square(policy="base", demonstrations=count, picked_by="scorer_0")
        report.add(f"base.{count}", f"{count} demonstrations: test success", success(base), "%", table)
        text = f"{count} demonstrations: gain from picking 1 of 10 candidates"
        report.add(f"picking.{count}", text, gain(picked, base), "points", table)
    twice = {"policy": "base", "group": (1, 2)}
    difference = gain(square(**twice, picked_by="scorer_0"), square(**twice))
    text = "60 demonstrations: the same with 10 instead of 5 episodes per scene"
    report.add("picking.60_twice", text, difference, "points", table)
    for epochs in EPOCHS:
        rows = square(policy="base", demonstrations=300, epochs=epochs)
        text = f"300 demonstrations, {epochs} epochs: test success"
        report.add(f"success_by_epoch.{epochs}", text, success(rows), "%", table)
    copied = pick(read("quoted.csv"), number="candidate_spread_by_epoch")["value"]
    for epochs, value in zip(EPOCHS, copied, strict=True):
        text = f"144 demonstrations, {epochs} epochs: spread of the candidates (copied)"
        report.add(f"spread_by_epoch.{epochs}", text, value, "mm", "quoted.csv")


def rescued_within(rows: Table, tries: int) -> Estimate:
    """How many failures at least one of ``tries`` tries rescues, on average over the order of the recorded tries."""
    counts = zip(rows["trials"].tolist(), rows["successes"].tolist(), strict=True)
    chance = np.array([1 - comb(trials - good, tries) / comb(trials, tries) for trials, good in counts])
    return bootstrap_mean(chance).times(len(chance))


def rescued_within_projected(rows: Table, tries: int) -> Estimate:
    """The same if every try succeeded with the rate measured on that failure. A little too low."""
    chance = 1 - (1 - rows["successes"] / rows["trials"]) ** tries
    return bootstrap_mean(chance).times(len(chance))


def practice_retries(report: Report) -> None:
    """Round 1: 20 tries per failure for the policy alone and with its scorer."""
    table = "square_retries.csv"
    texts = {"policy": "policy alone", "teacher": "policy and scorer"}
    arm = {name: pick(read(table), round=1, arm=name) for name in texts}
    of_all = f"of {len(arm['policy']['scene'])}"
    for name, text in texts.items():
        report.add(f"per_try.{name}", f"round 1, successful tries, {text}", success(arm[name]), "%", table)
    text = "round 1, successful tries, difference"
    report.add("per_try.gain", text, gain(arm["teacher"], arm["policy"]), "points", table)
    for key, count, remark in (
        ("rescued_within", rescued_within, ""),
        ("rescued_within_projected", rescued_within_projected, " (projected from the rates)"),
    ):
        for name, who in texts.items():
            for tries in (1, 2, 5, 10, 20):
                text = f"round 1, failures rescued within {tries} tr{'y' if tries == 1 else 'ies'}, {who}{remark}"
                report.add(f"{key}.{name}.{tries}", text, count(arm[name], tries), of_all, table)
    never = (arm["policy"]["successes"] == 0) & (arm["teacher"]["successes"] == 0)
    report.add("never_rescued", "round 1, failures that none of the 40 tries rescues", int(never.sum()), of_all, table)
    first = {name: rows["successes_first_10"] for name, rows in arm.items()}
    second = {name: rows["successes"] - first[name] for name, rows in arm.items()}
    for key, wins in (("first", first), ("second", second)):
        only = (wins["policy"] == 0) & (wins["teacher"] > 0)
        text = f"round 1, rescued by policy and scorer only, {key} ten tries"
        report.add(f"only_teacher.{key}_ten", text, int(only.sum()), of_all, table)


def practice_rounds(report: Report) -> None:
    """Success, lead of the scorer, spread of the candidates and cost, round by round."""
    table, costs = "square_tests.csv", read("square_rounds.csv")
    names = ("base", "round_1", "round_2", "round_3")
    spent = 0
    for number, name in enumerate(names):
        rows, key = square(policy=name), f"rounds.{number}"
        when = f"after round {number}" if number else "before practice"
        report.add(f"{key}.success", f"{when}: test success", success(rows), "%", table)
        if number:
            for seed in np.unique(rows["seed"]).tolist():
                value = 100 * float(scene_rates(pick(rows, seed=seed)).mean())
                report.add(f"{key}.seeds.{seed}", f"{when}: training seed {seed}", value, "%", table)
            difference = gain(rows, square(policy=names[number - 1]))
            report.add(f"{key}.gain", f"round {number}: gain", difference, "points", table)
            many = read("square_scorer_scenes.csv")
            difference = bootstrap_mean(many[name] - many[names[number - 1]]).times(100)
            text = f"round {number}: gain on the scorer's 6,048 scenes (one seed)"
            report.add(f"{key}.gain_on_scorer_scenes", text, difference, "points", "square_scorer_scenes.csv")
        picked, alone = square(policy=name, seed=233, picked_by=f"scorer_{number}"), pick(rows, seed=233)
        text = f"{when}: test success of policy and scorer (seed 233)"
        report.add(f"{key}.with_scorer", text, success(picked), "%", table)
        text = f"{when}: lead of policy and scorer over the policy (seed 233)"
        report.add(f"{key}.lead", text, gain(picked, alone), "points", table)
        states = pick(read("candidate_spread.csv"), task="square", policy=name)
        medians = [np.median(pick(states, seed=seed)["own_mm"]) for seed in np.unique(states["seed"]).tolist()]
        text = f"{when}: spread of the policy's candidates"
        report.add(f"{key}.spread", text, float(np.mean(medians)), "mm", "candidate_spread.csv")
        report.add(f"{key}.steps", f"{when}: simulator steps so far", spent, "steps", "square_rounds.csv")
        if number < len(names) - 1:
            failures = int(costs["practice_failures"][number])
            rescued = pick(read("square_retries.csv"), round=number + 1, arm="teacher")["successes"] > 0
            text = f"{when}: failures on 300 new practice scenes"
            report.add(f"{key}.failures", text, failures, "of 300", "square_rounds.csv")
            text = f"{when}: rescued within 20 tries by policy and scorer"
            report.add(f"{key}.rescued", text, int(rescued.sum()), f"of {failures}", "square_retries.csv")
            spent += sum(int(costs[part][number]) for part in ("scorer_steps", "practice_steps", "retry_steps"))
    table = "square_retries.csv"
    new, old = (pick(read(table), round=3, arm=arm) for arm in ("teacher", "teacher_old_scorer"))
    text = "round 3, successful tries: the new scorer minus the one of the round before"
    report.add("new_scorer_minus_old", text, gain(new, old), "points", table)


def practice_difficulty(report: Report) -> None:
    """The gain of round 1 on hard, medium and easy test scenes, sorted by episodes that do not count for it."""
    sorting, after, before = square(policy="base", group=2), square(policy="round_1"), square(policy="base")
    for level, wins in (("hard", (0, 1)), ("medium", (2, 3)), ("easy", (4, 5))):
        scenes = tuple(pick(sorting, successes=wins)["scene"].tolist())
        difference = gain(pick(after, scene=scenes), pick(before, scene=scenes))
        text = f"round 1: gain on the {len(scenes)} {level} test scenes"
        report.add(f"difficulty.{level}", text, difference, "points", "square_tests.csv")


def practice_without_scorer(report: Report) -> None:
    """The same first round without a scorer: the policy just retries its failures."""
    table, plain = "square_tests.csv", square(policy="plain_retries")
    report.add("plain.success", "plain retries, no scorer: test success", success(plain), "%", table)
    report.add("plain.gain", "plain retries, no scorer: gain", gain(plain, square(policy="base")), "points", table)
    difference = gain(square(policy="round_1"), plain)
    report.add("plain.scorer_minus_plain", "round 1: with scorer minus plain retries", difference, "points", table)
    table = "square_retries.csv"
    for arm, text in (("policy", "plain retries"), ("teacher", "with scorer")):
        rows = pick(read(table), round=1, arm=arm)
        rescued, steps = int((rows["successes"] > 0).sum()), int(rows["steps_to_first_success"].sum())
        report.add(f"plain.episodes.{arm}", f"round 1, {text}: rescues to learn from", rescued, "", table)
        report.add(f"plain.steps.{arm}", f"round 1, {text}: simulator steps of the retries", steps, "steps", table)
    table, text = "square_rounds.csv", "round 1: simulator steps to train the scorer"
    report.add("plain.steps.scorer", text, int(read(table)["scorer_steps"][0]), "steps", table)


def value_credit(report: Report) -> None:
    """Experiment 13: learn from the good parts of failed attempts too."""
    title = "13. Credit for the good parts of failed attempts (Square, the same attempts as the plain retries)"
    report.section("value_credit", title)
    segments, plain = read("credited_segments.csv"), square(policy="plain_retries")
    failed = segments["success"] == 0
    for name, text in (("credit_1", "good = the value rises"), ("credit_2", "good = the value rises clearly")):
        rows, table = square(policy=name), "square_tests.csv"
        report.add(f"{name}.success", f"{text}: test success", success(rows), "%", table)
        report.add(f"{name}.minus_plain", f"{text}: minus plain retries", gain(rows, plain), "points", table)
        good = segments[f"good_{name}"]
        share = bootstrap_ratio(scene_sums(segments, good * failed), scene_sums(segments, good)).times(100)
        text = f"{text}: good segments that come from failed attempts"
        report.add(f"{name}.good_from_failures", text, share, "%", "credited_segments.csv")
    count = segments["segments"]
    share = bootstrap_ratio(scene_sums(segments, count * failed), scene_sums(segments, count)).times(100)
    text = "for comparison: all segments that come from failed attempts"
    report.add("segments_from_failures", text, share, "%", "credited_segments.csv")

    table, curve = "value_by_step.csv", []
    for step in np.unique(read(table)["step"]).tolist():
        areas = pick(read(table), step=step)["auc"]
        number = bootstrap_mean(areas)
        curve.append([step, *(round(x, 4) for x in number), len(areas)])
        if step in (0, 96, 160, 224, 288, 352, 416):
            text = f"value model at step {step}: tells later success from later failure"
            report.add(f"auc_by_step.{step}", text, number, "AUC", table)
    columns = ("step", "auc", "low", "high", "scenes")
    report.tree["value_credit"]["auc_curve"] = dict(zip(columns, map(list, zip(*curve, strict=True)), strict=True))


def solved_scenes(rows: Table) -> np.ndarray:
    """One row per scene: the share of the training seeds that solve it in 0, 1, ... 5 of their five tries."""
    if set(rows["trials"].tolist()) != {5}:
        raise ValueError("every scene needs five tries")
    scenes = np.unique(rows["scene"], return_inverse=True)[1]
    counts = np.zeros((scenes.max() + 1, 6))
    np.add.at(counts, (scenes, rows["successes"]), 1)
    return counts / counts.sum(axis=1, keepdims=True)


def surer(report: Report) -> None:
    """Asked after the study: does practice make a policy able to do more, or only surer of what it can do?"""
    title = "What practice changes: scenes solved in none, some or all of five tries (asked after the study)"
    report.section("surer", title)
    trained = {f"round_{number}": f"after round {number}" for number in (1, 2, 3)}
    policies = {name: square(policy=name) for name in ("base", *trained, "plain_retries")}
    policies |= {f"people_{count}": square(policy="base", demonstrations=count) for count in (144, 300)}
    texts = {"base": "before practice", **trained, "plain_retries": "after plain retries"}
    texts |= {f"people_{count}": f"{count} demonstrations" for count in (144, 300)}
    against_base = [name for name in policies if name != "base"]
    surer_on(report, "square", policies, texts, [(name, "base") for name in against_base], "square_tests.csv")

    table = "square_tests.csv"
    rescued = np.cumsum(read("square_rounds.csv")["rescued"])
    for own, people in (("round_1", "people_144"), ("round_3", "people_300")):
        episodes = 60 + int(rescued[int(own[-1]) - 1])
        text = f"Square, {texts[own]}: episodes learned from, 60 of them from people"
        report.add(f"square.{own}.episodes", text, episodes, "", "square_rounds.csv")
        difference = gain(policies[people], policies[own])
        text = f"Square, {texts[people]} minus {texts[own]}: test success"
        report.add(f"square.{people}_minus_{own}.success", text, difference, "points", table)
    minus = [("people_300", "round_3")]
    surer_on(report, "square", {}, texts, minus, table, policies)

    twice = scene_sums(rows := square(policy="base", group=(1, 2)), rows["successes"])
    lost = tuple(np.flatnonzero(twice == 0).tolist())
    text = "Square: scenes that the policy never solves in ten tries before practice"
    report.add("square.lost.scenes", text, len(lost), "of 200", table)
    for name in ("round_1", "round_3", "people_144", "people_300"):
        text = f"Square, {texts[name]}: test success on these scenes"
        report.add(f"square.lost.{name}", text, success(pick(policies[name], scene=lost)), "%", table)

    table = "transport_tests.csv"
    policies = {name: pick(read(table), policy=name) for name in ("base", "own_retries", "teacher_retries")}
    texts = {"base": "before", "own_retries": "after its own rescues", "teacher_retries": "after those with scorer"}
    pairs = [("own_retries", "base"), ("teacher_retries", "base")]
    surer_on(report, "transport", policies, texts, pairs, table)


def surer_on(
    report: Report,
    task: str,
    shown: dict[str, Table],
    texts: dict[str, str],
    pairs: list[tuple[str, str]],
    table: str,
    policies: dict[str, Table] | None = None,
) -> None:
    """The scenes that every policy in ``shown`` solves never and always, and how pairs of policies differ in them."""
    solved = {name: solved_scenes(rows) for name, rows in (policies or shown).items()}
    ends = {"never": 0, "always": 5}
    for name in shown:
        for end, column in ends.items():
            number = bootstrap_mean(solved[name][:, column]).times(100)
            report.add(
                f"{task}.{name}.{end}", f"{task.capitalize()}, {texts[name]}: scenes {end} solved", number, "%", table
            )
        shares = [round(100 * share, 2) for share in solved[name].mean(axis=0).tolist()]
        report.tree["surer"][task][name]["scenes_solved_in_0_to_5_tries"] = shares
    for after, before in pairs:
        for end, column in ends.items():
            difference = bootstrap_mean(solved[after][:, column] - solved[before][:, column]).times(100)
            text = f"{task.capitalize()}, {texts[after]} minus {texts[before]}: scenes {end} solved"
            report.add(f"{task}.{after}_minus_{before}.{end}", text, difference, "points", table)


QUESTIONS = (
    reproduction,
    saved_from_the_middle,
    skill_or_luck,
    transfer,
    which_rescue,
    when_to_step_in,
    picking,
    first_loop,
    practice,
    value_credit,
    surer,
)


def study() -> Report:
    """All numbers, in the order of the study."""
    report = Report()
    for question in QUESTIONS:
        question(report)
    return report


def main() -> None:
    """Print the numbers and write study/results.json."""
    report = study()
    print("\n".join(report.lines[1:]))
    target = STUDY / "results.json"
    target.write_text(json.dumps(report.tree, indent=1) + "\n", encoding="utf-8")
    print(f"\n{report.numbers} numbers, also written to {target.relative_to(STUDY.parent)}")


if __name__ == "__main__":
    main()
