"""Recompute every headline number of the study from the tables in study/tables.

    python scripts/study_report.py

Prints one line per number (what it is, its value with a 95 % interval, the table it comes from) and writes
the same numbers to study/results.json. Needs numpy and nothing else. study/README.md explains the tables.

The intervals:
    bootstrap   the scenes (or the failed episodes) are drawn again with replacement, 10,000 times. All attempts
                on one scene stay together, and two policies are always compared scene by scene.
    Wilson      for a share of failed episodes, and for the pooled attempts of the first question.
    Student's t over the ten repetitions of the last experiment, each with other demonstrations, scenes and trainings.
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
T_OF_TEN = 2.2622  # 97.5 % point of Student's t with nine degrees of freedom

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


def resampled_means(values: np.ndarray, seed: int = SEED) -> np.ndarray:
    """Means of 10,000 samples drawn from the rows of ``values`` with replacement, in small blocks: much faster."""
    rng, count = np.random.default_rng(seed), len(values)
    block = max(1, min(RESAMPLES, 100_000 // count))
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


def over_repetitions(values: np.ndarray) -> Estimate:
    """Mean of one value for each of the ten repetitions, with the interval of Student's t."""
    if len(values) != 10:
        raise ValueError(f"ten repetitions expected, not {len(values)}")
    half = T_OF_TEN * values.std(ddof=1) / np.sqrt(len(values))
    return Estimate(float(values.mean()), float(values.mean() - half), float(values.mean() + half))


def difference_of_gains(first: np.ndarray, second: np.ndarray) -> Estimate:
    """Mean of ``first`` minus mean of ``second``, two gains on different scenes, each drawn again on its own."""
    samples = resampled_means(first) - resampled_means(second, seed=SEED + 1)
    return Estimate(float(first.mean() - second.mean()), *middle_95(samples)).times(100)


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


def practised_scenes(report: Report) -> None:
    """Asked after the study: is the gain as large on new scenes as on those that the policy has practised?"""
    title = "Is the gain the same on the 100 practised scenes and on 200 new ones? (asked after the study)"
    report.section("practised_scenes", title)
    table = "practised_scenes.csv"
    for task in TASKS:
        for method in ("SOE", "SIME", "DP"):
            start = "DP" if method == "SIME" else method
            practised, new = (
                [pick(read(name), task=task, method=how, round=number) for how, number in ((start, 0), (method, 1))]
                for name in (table, "reproduction.csv")
            )
            name, key = f"{task.capitalize()}, {method}", f"{task}.{method}"
            report.add(f"{key}.before", f"{name}: practised scenes, before", success(practised[0]), "%", table)
            report.add(f"{key}.after", f"{name}: practised scenes, after one round", success(practised[1]), "%", table)
            gains = [scene_rates(after) - scene_rates(before) for before, after in (practised, new)]
            report.add(f"{key}.gain", f"{name}: gain there", bootstrap_mean(gains[0]).times(100), "points", table)
            text = f"{name}: that gain minus the one on new scenes"
            report.add(f"{key}.minus_new", text, difference_of_gains(*gains), "points", "both tables")


def saved_from_the_middle(report: Report) -> None:
    """Question 1: retries that start in the middle of a failed episode."""
    report.section("saved_from_the_middle", "1. Can a failed attempt still be saved from its middle?")
    table = "middle_retries.csv"
    ways = {
        "fresh_noise": "fresh noise",
        "fresh_noise_again": "fresh noise, measured again",
        "one_chunk": "one perturbed chunk",
        "to_the_end": "perturbed to the end",
    }
    places = {"start": "from step 0", "before": "just before the point of no return", "after": "after that point"}
    for task in TASKS:
        name = task.capitalize()
        point = pick(read("failures.csv"), task=task)["point_of_no_return"]
        retries = pick(read(table), task=task)
        later = pick(retries, position=("before", "after"))
        midway = point[point > 0]
        of_all = f"of {len(point)}"

        # Both perturbations together have twice as many tries as each of them; so each is given on its own, too.
        saved = {way: is_saved(pick(later, arm=way)) for way in ("fresh_noise_again", "one_chunk", "to_the_end")}
        either = saved["one_chunk"] | saved["to_the_end"]
        text = f"{name}: failures saved after step 0 by either perturbation"
        report.add(f"{task}.saved", text, either.sum(), of_all, table)
        share = wilson(either.sum(), len(point)).times(100)
        report.add(f"{task}.saved_share", f"{name}: the same as a share", share, "%", table)
        for way, failures in saved.items():
            share = wilson(failures.sum(), len(point)).times(100)
            report.add(f"{task}.saved_by.{way}", f"{name}: failures saved by {ways[way]}", share, "%", table)
        for way in ("one_chunk", "to_the_end"):
            difference = bootstrap_mean(saved[way].astype(float) - saved["fresh_noise_again"]).times(100)
            text = f"{name}: failures saved, {ways[way]} minus fresh noise"
            report.add(f"{task}.saved_by.{way}_minus_fresh_noise", text, difference, "points", table)
        for way, baseline, key in (
            ("one_chunk", "fresh_noise", "one_chunk_gain"),
            ("one_chunk", "fresh_noise_again", "one_chunk_gain_checked"),
            ("to_the_end", "fresh_noise", "to_the_end_gain"),
            ("to_the_end", "fresh_noise_again", "to_the_end_gain_checked"),
            ("one_chunk", "to_the_end", "one_chunk_minus_to_the_end"),
        ):
            difference = moment_gain(pick(later, arm=way), pick(later, arm=baseline))
            report.add(f"{task}.{key}", f"{name}: {ways[way]} minus {ways[baseline]}", difference, "points", table)

        # A failure that is lost in the middle has a moment to repair. One that is lost from step 0 has none.
        lost = pick(read("failures.csv"), task=task)
        point_by_scene = lost["point_of_no_return"][np.argsort(lost["scene"])]
        beyond = pick(retries, position="after")  # at that point and later
        for key, kind, these in (
            ("lost_midway", "lost midway", point_by_scene > 0),
            ("lost_at_step_0", "lost from step 0", point_by_scene == 0),
        ):
            for way in ("fresh_noise_again", "one_chunk"):
                for place, rows, where_ in (("", later, ""), ("_beyond", beyond, ", only from that point on")):
                    count = is_saved(pick(rows, arm=way))[these].sum()
                    text = f"{name}, {kind}: saved by {ways[way]}{where_}"
                    report.add(f"{task}.{key}_saved{place}.{way}", text, count, f"of {these.sum()}", table)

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
                if not len(rows["trials"]):  # from step 0, fresh noise was measured only once
                    continue
                share = wilson(rows["successes"].sum(), rows["trials"].sum()).times(100)
                report.add(f"{task}.{place}.{way}", f"{name}: {way_text}, {place_text}", share, "%", table)


def is_saved(rows: Table) -> np.ndarray:
    """For every failed episode: did at least one try work?"""
    return scene_sums(rows, rows["successes"]) > 0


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


NEARNESS = ("alike", "near", "far", "very_far")  # by distance, split afterwards


def transfer(report: Report) -> None:
    """Question 3: a rescue borrowed from a similar moment of another failed episode."""
    report.section("transfer", "3. Does a rescue transfer to another failure? (Transport)")
    table, stored = "borrowed_rescues.csv", pick(read("stored_rescues.csv"), task="transport")
    fresh, own = pick(stored, arm="fresh_perturbation"), pick(stored, arm="same_latent_noise")
    everywhere = read(table)
    near = where(everywhere, everywhere["distance"] < NEAR)
    report.add("moments", "moments with a similar moment in another failure", len(near["scene"]), "", table)
    report.add("failures", "failed episodes they belong to", len(np.unique(near["scene"])), "", table)
    report.add("borrowed", "borrowed rescue", success(near), "%", table)
    there = success(at_moments(fresh, moments_of(near)))
    report.add("fresh_there", "a fresh perturbation at the same moments", there, "%", "stored_rescues.csv")
    text = "borrowed rescue minus a fresh perturbation"
    report.add("borrowed_gain", text, moment_gain(near, fresh), "points", table)
    report.add("borrowed_gain_everywhere", f"{text}, all 120 moments", moment_gain(everywhere, fresh), "points", table)
    alone = pick(read("middle_retries.csv"), task="transport", arm="fresh_noise_again")
    alone = success(at_moments(alone, moments_of(everywhere)))
    report.add("alone_everywhere", "the policy alone, all 120 moments", alone, "%", "middle_retries.csv")
    difference = moment_gain(at_moments(own, moments_of(near)), fresh)
    text = "the failure's own rescue minus a fresh perturbation, at the similar moments"
    report.add("own_gain", text, difference, "points", "stored_rescues.csv")
    limits = (0, NEAR, 2.0, 2.6, np.inf)
    for key, low, high in zip(NEARNESS, limits, limits[1:], strict=False):
        there = where(everywhere, (everywhere["distance"] >= low) & (everywhere["distance"] < high))
        text = f"distance {low:g} and more" if high == np.inf else f"distance {low:g} to {high:g}"
        report.add(f"by_distance.{key}.moments", f"{text}: moments", len(there["scene"]), "", table)
        report.add(f"by_distance.{key}.borrowed", f"{text}: borrowed rescue", success(there), "%", table)
        new = success(at_moments(fresh, moments_of(there)))
        report.add(f"by_distance.{key}.fresh", f"{text}: a fresh perturbation", new, "%", "stored_rescues.csv")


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
    found = []
    for rate, worked in zip(rates, good, strict=True):  # one repeat after the other: much faster than all at once
        pairs = worked[:, :, None] & ~worked[:, None, :]
        left, right = rate[:, :, None], rate[:, None, :]
        won = (((left > right) + 0.5 * (left == right)) * pairs).sum(axis=(-1, -2))
        count = pairs.sum(axis=(-1, -2))
        found.append(won[count > 0] / count[count > 0])
    return float(np.concatenate(found).mean())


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
    same_failures(report, "solved", arm["policy"]["successes"], arm["teacher"]["successes"], "ten tries", table)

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


def same_failures(report: Report, key: str, plain: np.ndarray, guided: np.ndarray, tries: str, table: str) -> None:
    """How many failures the policy alone and the policy with its scorer solve, and how many of them are the same."""
    plain, guided, of_all = plain > 0, guided > 0, f"of {len(plain)}"
    for name, text, solved in (
        ("policy", "the policy alone", plain),
        ("teacher", "policy and scorer", guided),
        ("both", "both", plain & guided),
        ("only_policy", "only the policy alone", plain & ~guided),
        ("only_teacher", "only policy and scorer", guided & ~plain),
        ("neither", "neither", ~plain & ~guided),
    ):
        report.add(f"{key}.{name}", f"failures solved within {tries}: {text}", int(solved.sum()), of_all, table)


KINDS = {"unlucky": (4, 10), "hard": (1, 3), "never_saved": (0, 0)}  # of ten other plain retries, fixed beforehand
FINER = {"0_to_3": (0, 3), "4_to_5": (4, 5), "6_to_7": (6, 7), "8_to_10": (8, 10)}  # the same, split afterwards
EXPLORING = {
    "perturbed": "every decision, noise 2, as published",
    "perturbed_gently": "every decision, noise 0.7",
    "path_only": "every decision, no noise",
    "every_other": "every other decision, noise 2",
    "every_other_gently": "every other decision, noise 0.7",
    "every_other_path_only": "every other decision, no noise",
    "half_at_random": "half of the decisions at random, noise 2",
}
PICKING = {
    "picks_from_10_own": "scorer picks from 10 of its own",
    "picks_from_5_own_5_perturbed": "scorer picks from 5 of its own and 5 of SOE's",
    "random_from_5_own_5_perturbed": "chance picks from 5 of its own and 5 of SOE's",
    "picks_from_10_perturbed": "scorer picks from 10 of SOE's",
}


def exploring(report: Report) -> None:
    """Side experiments of question 8: ways to explore in the retries, on failures of different kinds."""
    title = "8. When does exploring help? (Transport, 300 demonstrations, 131 failures, 10 retries each)"
    report.section("exploring", title)
    table = "transport_retries.csv"
    rows = {name: pick(read(table), arm=name) for name in ("policy", "policy_again", *EXPLORING, *PICKING)}
    luck = rows["policy_again"]["successes"]
    kinds = {name: (luck >= low) & (luck <= high) for name, (low, high) in KINDS.items()}
    of_all = f"of {len(luck)}"
    for kind, (low, high) in KINDS.items():
        text = f"failures that {low} to {high} of ten other plain retries save" if high else "failures that none saves"
        report.add(f"failures.{kind}", f"{kind.replace('_', ' ')}: {text}", int(kinds[kind].sum()), of_all, table)
        plain = success(where(rows["policy"], kinds[kind]))
        report.add(f"plain.{kind}", f"{kind.replace('_', ' ')}: successful plain retries", plain, "%", table)
    for name, text in (EXPLORING | PICKING).items():
        report.add(f"{name}.success", f"{text}: successful retries", success(rows[name]), "%", table)
        report.add(f"{name}.gain", f"{text}: minus plain", gain(rows[name], rows["policy"]), "points", table)
        for kind in ("unlucky", "hard"):
            difference = gain(where(rows[name], kinds[kind]), where(rows["policy"], kinds[kind]))
            report.add(f"{name}.{kind}", f"  the same on {kind} failures", difference, "points", table)
    for key, first, second, what in (
        ("noise_alone", "every_other", "every_other_path_only", "every other decision: noise 2 minus none"),
        ("picking_alone", "picks_from_10_perturbed", "perturbed_gently", "SOE's plans: picked minus not picked"),
        ("more_choice", "picks_from_5_own_5_perturbed", "picks_from_10_own", "picking: SOE's plans added minus not"),
    ):
        report.add(f"{key}.all", what, gain(rows[first], rows[second]), "points", table)
        difference = gain(where(rows[first], kinds["hard"]), where(rows[second], kinds["hard"]))
        report.add(f"{key}.hard", "  the same on hard failures", difference, "points", table)
    for count in (1500, 3000, 6000):
        fewer = gain(pick(read(table), arm=f"teacher_{count}_episodes"), pick(read(table), arm="teacher"))
        text = f"scorer trained on {count:,} episodes minus on 12,000: successful retries"
        report.add(f"scorer_episodes.{count}", text, fewer, "points", table)
    exploring_by_luck(report, rows, table)
    rescued_sooner(report, rows, table)


def exploring_by_luck(report: Report, rows: dict[str, Table], table: str) -> None:
    """Asked after the study: how does the use of exploring depend on how often trying again works?

    The failures are sorted by one half of the plain retries and compared with the other half, so that luck in sorting
    does not come back as a difference. For the slope this is done both ways.
    """
    ways = {"policy": "plain retries", "every_other": "every other decision", "perturbed": "every decision"}
    luck = rows["policy_again"]["successes"]
    for name, (low, high) in FINER.items():
        these = {way: where(rows[way], (luck >= low) & (luck <= high)) for way in ways}
        words = f"{low} to {high} of ten others work"
        report.add(f"by_luck.{name}.failures", f"{words}: failures", len(these["policy"]["scene"]), "", table)
        for way, text in ways.items():
            report.add(f"by_luck.{name}.{way}", f"{words}: retries that work, {text}", success(these[way]), "%", table)
        for way in ("every_other", "perturbed"):
            difference = gain(these[way], these["policy"])
            report.add(
                f"by_luck.{name}.{way}_minus_policy", f"{words}: {ways[way]} minus plain", difference, "points", table
            )
    for sorter, other, remark in (("policy_again", "policy", ""), ("policy", "policy_again", ", halves swapped")):
        for way in ("every_other", "perturbed"):
            lead = 100 * (scene_rates(rows[way]) - scene_rates(rows[other]))
            slope, zero = line(rows[sorter]["successes"].astype(float), lead)
            key = f"lead.{way}{'_swapped' if remark else ''}"
            text = f"{ways[way]}: its lead changes with each further success of ten{remark}"
            report.add(f"{key}.slope", text, slope, "points", table)
            report.add(
                f"{key}.zero_at", f"{ways[way]}: it leads below so many successes of ten{remark}", zero, "", table
            )


def rescued_sooner(report: Report, rows: dict[str, Table], table: str) -> None:
    """Asked after the study, too: how many failures does either way rescue with the same number of tries?"""
    both = {name: rows["policy"][name] + rows["policy_again"][name] for name in ("trials", "successes")}
    for tries in (3, 5, 10):
        plain, explored = chance_within(both, tries), chance_within(rows["every_other"], tries)
        for way, text, number, unit in (
            ("policy", "plain retries", plain, "%"),
            ("every_other", "exploring in every other decision", explored, "%"),
            ("every_other_minus_policy", "the difference", explored - plain, "points"),
        ):
            what = f"failures rescued within {tries} tries, {text}"
            report.add(f"rescued_within.{tries}.{way}", what, bootstrap_mean(number).times(100), unit, table)


def line(x: np.ndarray, y: np.ndarray) -> tuple[Estimate, Estimate]:
    """The slope of the straight line through the points, and where it crosses zero, drawing the points again."""

    def fit(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        total = weights.sum(axis=1)
        mean_x, mean_y = weights @ x / total, weights @ y / total
        slope = (weights @ (x * y) / total - mean_x * mean_y) / (weights @ x**2 / total - mean_x**2)
        return slope, mean_x - mean_y / slope

    slope, zero = (float(value[0]) for value in fit(np.ones((1, len(x)))))
    drawn = np.random.default_rng(SEED).multinomial(len(x), np.full(len(x), 1 / len(x)), size=RESAMPLES)
    slopes, zeros = fit(drawn.astype(float))
    return Estimate(slope, *middle_95(slopes)), Estimate(zero, *middle_95(zeros))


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


def chance_within(rows: Table, tries: int) -> np.ndarray:
    """Per failure: does at least one of ``tries`` tries rescue it? On average over the order of the recorded tries."""
    counts = zip(rows["trials"].tolist(), rows["successes"].tolist(), strict=True)
    return np.array([1 - comb(trials - good, tries) / comb(trials, tries) for trials, good in counts])


def rescued_within(rows: Table, tries: int) -> Estimate:
    """How many failures at least one of ``tries`` tries rescues."""
    chance = chance_within(rows, tries)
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
    same_failures(report, "solved", arm["policy"]["successes"], arm["teacher"]["successes"], "20 tries", table)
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


def scorer_and_motion(report: Report) -> None:
    """Asked when picking brought no better training data: does the scorer look at the motion, or at the situation?"""
    title = "12b. Does the scorer look at the motion, and does it matter how well the motions were chosen?"
    report.section("scorer_and_motion", title)
    table, rows = "verifier_check.csv", read("verifier_check.csv")
    ways = {
        "auc": "as they are",
        "auc_swapped_alike": "motions exchanged in similar situations",
        "auc_swapped_any": "motions exchanged in any situation",
    }
    for row, (task, policy) in enumerate(zip(rows["task"], rows["policy"], strict=True)):
        name = f"{policy}_{rows['scorer'][row]}" if task == "transport" else policy
        for column, text in ways.items():
            what = f"{task}, scorer {rows['scorer'][row]} of {policy}: {text}"
            report.add(f"{task}.{name}.{column}", what, rows[column][row], "AUC", table)

    # what it does with ten candidates, and whether the retries that a policy learned from were chosen well
    copied = read("quoted.csv")
    settings = {
        "square.base": "Square before practice",
        "square.round_1": "Square after round 1",
        "transport.base": "Transport with 300 demonstrations",
    }
    for name, setting, episodes in (
        ("square", "Square before practice", 6048),
        ("transport", settings["transport.base"], 12000),
    ):
        examples = pick(copied, number="examples_for_the_scorer", setting=f"{setting}: from {episodes} episodes")[
            "value"
        ]
        report.add(
            f"examples.{name}",
            f"{setting}: examples for the scorer, from {episodes:,} episodes (copied)",
            float(examples[0]),
            "",
            "quoted.csv",
        )
    auc = pick(copied, number="auc_on_held_out_scenes", setting=settings["transport.base"])["value"]
    report.add(
        "transport.base.auc",
        f"{settings['transport.base']}: scorer on held-out scenes (copied)",
        float(auc[0]),
        "AUC",
        "quoted.csv",
    )
    for name, setting in settings.items():
        apart = pick(copied, number="decisions_with_scores_apart", setting=setting)["value"]
        text = f"{setting}: decisions in which the scores of ten candidates differ by more than 0.01 (copied)"
        report.add(f"apart.{name}", text, float(apart[0]), "%", "quoted.csv")
    table = "verifier_choices.csv"
    for arm, who in (("policy", "plain retries"), ("teacher", "retries with the scorer")):
        for ended, how in ((1, "that worked"), (0, "that failed")):
            tries = pick(read(table), arm=arm, success=ended)
            name, matter = f"chosen.{arm}.{'worked' if ended else 'failed'}", scene_sums(tries, tries["matter"])
            share = bootstrap_ratio(matter, scene_sums(tries, tries["decisions"])).times(100)
            report.add(f"{name}.matter", f"{who} {how}: decisions in which the scores differ", share, "%", table)
            for column, text in (("best", "among the best tenth"), ("worst", "among the worst tenth")):
                share = bootstrap_ratio(scene_sums(tries, tries[column]), matter).times(100)
                report.add(f"{name}.{column}", f"{who} {how}: motion {text} in these decisions", share, "%", table)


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
    count, low, good_low = (segments[column] for column in ("segments", "low_value", "good_credit_1_low_value"))
    good = segments["good_credit_1"]
    for key, text, top, bottom in (
        ("of_failed", "share of the segments of failed attempts", low * failed, count * failed),
        ("called_good", "of these, segments called good (the value rises)", good_low * failed, low * failed),
        ("of_good", "their share of all good segments", good_low * failed, good),
    ):
        share = bootstrap_ratio(scene_sums(segments, top), scene_sums(segments, bottom)).times(100)
        report.add(f"lost.{key}", f"already lost (value below 0.02): {text}", share, "%", "credited_segments.csv")
    early, clear = segments["good_credit_2_early"], segments["good_credit_2"]
    share = bootstrap_ratio(scene_sums(segments, early), scene_sums(segments, clear)).times(100)
    text = "good = the value rises clearly: good segments in the first eight seconds"
    report.add("credit_2.good_early", text, share, "%", "credited_segments.csv")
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


def each_repetition(rows: Table, column: str, factor: float = 100) -> np.ndarray:
    """The average of a column in each of the ten repetitions."""
    seeds = np.unique(rows["repetition"])
    return factor * np.array([rows[column][rows["repetition"] == seed].mean() for seed in seeds])


def yardstick(report: Report) -> None:
    """After the study, on a CPU: what is a success of its own worth, compared with a person's in the same scene?"""
    title = "The yardstick: one round with its own successes, or with a person's in the same scenes (Square, on a CPU)"
    report.section("yardstick", title)
    table, tests = "cpu_tests.csv", read("cpu_tests.csv")
    texts = {"before": "before", "own": "with its own successes", "shown": "with a person's"}
    rate = {policy: each_repetition(pick(tests, policy=policy), "success") for policy in texts}
    for policy, text in texts.items():
        report.add(f"{policy}.success", f"{text}: test success", over_repetitions(rate[policy]), "%", table)
        report.tree["yardstick"][policy]["each"] = [round(value, 2) for value in rate[policy].tolist()]
    for after, before in (("own", "before"), ("shown", "before"), ("shown", "own")):
        text = f"{texts[after]} minus {texts[before]}"
        report.add(f"{after}_minus_{before}", text, over_repetitions(rate[after] - rate[before]), "points", table)

    table, rows = "cpu_failures.csv", read("cpu_failures.csv")
    rows = rows | {"rescued": rows["tries"] > 0, "at_once": rows["tries"] == 1}
    failures = np.bincount(rows["repetition"])
    report.add("failures", "failures in 170 practised scenes", failures.mean(), "", table)
    report.add(
        "rescued", "of them rescued within ten tries", over_repetitions(each_repetition(rows, "rescued")), "%", table
    )
    itself, exploring = (each_repetition(rows, column) for column in ("at_once", "explored"))
    for key, text, values, unit in (
        ("itself", "one retry of each failure works, the policy itself", itself, "%"),
        ("exploring", "one retry of each failure works, exploring in every plan", exploring, "%"),
        ("difference", "the second minus the first", exploring - itself, "points"),
    ):
        report.add(f"one_retry.{key}", text, over_repetitions(values), unit, table)
    rescued = where(rows, rows["rescued"])
    report.add("added", "successes to learn from", np.bincount(rescued["repetition"]).mean(), "", table)
    for whose, text in (("own", "the policy's successes"), ("shown", "the person's")):
        steps = each_repetition(rescued, f"{whose}_steps", 1)
        report.add(f"{whose}.steps", f"{text}: length", over_repetitions(steps), "steps", table)
        twice = each_repetition(rescued | {"twice": rescued[f"{whose}_grasps"] > 1}, "twice")
        report.add(f"{whose}.grasps", f"{text}: the gripper closes more than once", over_repetitions(twice), "%", table)


def repaired(report: Report) -> None:
    """The failures of the small policy, second by second: were they decided on the way, and does one changed second help?"""
    report.section(
        "repaired", "Can a failure be repaired by changing one second? (Square, on a CPU, ten tries per second)"
    )
    table, rows = "cpu_moments.csv", read("cpu_moments.csv")
    seconds = len(np.unique(rows["second"]))
    alone, changed = (rows[way].reshape(-1, seconds) for way in ("alone", "changed"))
    still_open = alone >= 2  # of ten tries from this second
    lost = np.where(still_open.any(axis=1), seconds - still_open[:, ::-1].argmax(axis=1), 0)
    later = np.arange(seconds) >= lost[:, None]
    midway = (lost > 0) & (lost < seconds)
    of_all = f"of {len(lost)}"
    report.add("lost_at_the_start", "failures that were lost from the first second", (lost == 0).sum(), of_all, table)
    report.add("lost_midway", "failures that were decided on the way", midway.sum(), of_all, table)
    for way, counts, text in (("alone", alone, "the policy alone"), ("changed", changed, "one changed second")):
        saved = ((counts > 0) & later).any(axis=1) & midway
        report.add(f"saved.{way}", f"of these, saved from there on by {text}", saved.sum(), f"of {midway.sum()}", table)


def explained(report: Report) -> None:
    """The check after it: when is exploring worth it, and what does practice change?"""
    title = "When is exploring worth it, and what does practice change? (Square, on a CPU, five new tries each)"
    report.section("explained", title)
    table, rows = "cpu_failures.csv", read("cpu_failures.csv")
    ways = {
        "itself": "the policy itself",
        "every_plan": "exploring in every plan",
        "every_second_plan": "in every other",
    }
    for kind, words, these in (
        ("all", "all failures", rows["tries"] >= 0),
        ("unlucky", "failures by bad luck", rows["tries"] > 0),
        ("hard", "hard failures", rows["tries"] == 0),
    ):
        some = where(rows, these)
        report.add(f"{kind}.failures", f"{words}: in one repetition", np.bincount(some["repetition"]).mean(), "", table)
        rate = {way: each_repetition(some, way, 100 / 5) for way in ways}
        for way, text in ways.items():
            report.add(
                f"{kind}.{way}", f"{words}: new tries that work, {text}", over_repetitions(rate[way]), "%", table
            )
        for way in ("every_plan", "every_second_plan"):
            difference = over_repetitions(rate[way] - rate["itself"])
            report.add(f"{kind}.{way}_minus_itself", f"{words}: {ways[way]} minus itself", difference, "points", table)

    for name, words, these in (
        ("none", "none of ten retries had worked", rows["tries"] == 0),
        ("4_to_10", "the 4th to 10th had", rows["tries"] > 3),
        ("2_to_3", "the 2nd or 3rd had", np.isin(rows["tries"], (2, 3))),
        ("1", "the first had", rows["tries"] == 1),
    ):
        some = where(rows, these)
        report.add(f"by_luck.{name}.failures", f"{words}: failures", len(some["tries"]), "", table)
        rate = {way: each_repetition(some, way, 100 / 5) for way in ways}
        for way, text in ways.items():
            report.add(
                f"by_luck.{name}.{way}",
                f"{words}: new tries that work, {text}",
                over_repetitions(rate[way]),
                "%",
                table,
            )
        for way in ("every_plan", "every_second_plan"):
            difference = over_repetitions(rate[way] - rate["itself"])
            report.add(
                f"by_luck.{name}.{way}_minus_itself", f"{words}: {ways[way]} minus itself", difference, "points", table
            )

    table, rows = "cpu_scenes.csv", read("cpu_scenes.csv")
    texts = {"before": "before", "own": "after practice", "shown": "after a person's solutions"}
    for end, count in (("never", 0), ("always", 5)):
        reached = rows | {"reached": rows["successes"] == count}
        share = {policy: each_repetition(pick(reached, policy=policy), "reached") for policy in texts}
        for policy, text in texts.items():
            report.add(f"{end}.{policy}", f"{text}: scenes {end} solved", over_repetitions(share[policy]), "%", table)
        for policy in ("own", "shown"):
            difference = over_repetitions(share[policy] - share["before"])
            report.add(
                f"{end}.{policy}_minus_before",
                f"{texts[policy]} minus before: {end} solved",
                difference,
                "points",
                table,
            )

    table, rows = "cpu_plans.csv", read("cpu_plans.csv")
    texts = {
        "before": "itself",
        "exploring": "exploring",
        "own": "after practice",
        "shown": "after a person's solutions",
    }
    for place, names in (("failures", ("before", "exploring")), ("test scenes", ("before", "own", "shown"))):
        for policy in names:
            apart = each_repetition(pick(rows, policy=policy, at_the_start_of=place), "apart_mm", 1)
            key, text = place.replace(" ", "_"), f"at the start of the {place}, ten plans lie apart, {texts[policy]}"
            report.add(f"apart.{key}.{policy}", text, over_repetitions(apart), "mm", table)


def practised_exploring(report: Report) -> None:
    """The last question: does a policy improve more if it explores in its retries?"""
    title = "Does a policy improve more if it explores in every other plan of its retries? (Square, on a CPU)"
    report.section("practised_exploring", title)
    table, tests = "cpu_explored.csv", read("cpu_explored.csv")
    before = each_repetition(pick(read("cpu_tests.csv"), policy="before"), "success")
    texts = {"own": "by itself", "explored": "with exploring"}
    success = {policy: each_repetition(pick(tests, policy=policy), "successes", 100 / 2) for policy in texts}
    for policy, text in texts.items():
        report.add(
            f"success.{policy}", f"after practice {text}: test success", over_repetitions(success[policy]), "%", table
        )
        report.tree["practised_exploring"]["success"][policy]["each"] = [round(v, 2) for v in success[policy].tolist()]
    for policy, text in texts.items():
        gain_of = over_repetitions(success[policy] - before)
        report.add(f"gain.{policy}", f"practice {text}: gain over the first policy", gain_of, "points", table)
    difference = over_repetitions(success["explored"] - success["own"])
    report.add("success.explored_minus_own", "with exploring minus by itself", difference, "points", table)
    for end, count in (("never", 0), ("always", 2)):
        reached = tests | {"reached": tests["successes"] == count}
        share = {policy: each_repetition(pick(reached, policy=policy), "reached") for policy in texts}
        for policy, text in texts.items():
            words = f"after practice {text}: scenes {end} solved in two tries"
            report.add(f"{end}.{policy}", words, over_repetitions(share[policy]), "%", table)
            report.tree["practised_exploring"][end][policy]["each"] = [round(v, 2) for v in share[policy].tolist()]
        difference = over_repetitions(share["explored"] - share["own"])
        report.add(
            f"{end}.explored_minus_own", f"{end} solved, with exploring minus by itself", difference, "points", table
        )

    table, rows = "cpu_failures.csv", read("cpu_failures.csv")
    columns = {"own": "tries", "explored": "exploring_tries"}
    for tries in range(1, 11):
        saved = {
            policy: each_repetition(rows | {"saved": (rows[column] > 0) & (rows[column] <= tries)}, "saved")
            for policy, column in columns.items()
        }
        words = f"failures rescued within {tries} {'try' if tries == 1 else 'tries'}"
        for policy, text in texts.items():
            report.add(
                f"rescued_within.{tries}.{policy}", f"{words}, {text}", over_repetitions(saved[policy]), "%", table
            )
        difference = over_repetitions(saved["explored"] - saved["own"])
        report.add(
            f"rescued_within.{tries}.explored_minus_own", f"{words}: the difference", difference, "points", table
        )
    rescued = where(rows, rows["exploring_tries"] > 0)
    report.add("added", "rescues found by exploring", np.bincount(rescued["repetition"]).mean(), "", table)
    steps = each_repetition(rescued, "exploring_steps", 1)
    report.add("steps", "their length", over_repetitions(steps), "steps", table)
    twice = each_repetition(rescued | {"twice": rescued["exploring_grasps"] > 1}, "twice")
    report.add("grasps", "in them the gripper closes more than once", over_repetitions(twice), "%", table)


QUESTIONS = (
    reproduction,
    practised_scenes,
    saved_from_the_middle,
    skill_or_luck,
    transfer,
    which_rescue,
    when_to_step_in,
    picking,
    first_loop,
    exploring,
    practice,
    scorer_and_motion,
    value_credit,
    surer,
    yardstick,
    explained,
    repaired,
    practised_exploring,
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
