"""The numbers of the study come out of its tables, and the tables are what study/README.md says."""

from __future__ import annotations

import csv
import importlib.util
import json
import re
from itertools import takewhile
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "study"
README = (STUDY / "README.md").read_text(encoding="utf-8")
TABLES = sorted(path.name for path in (STUDY / "tables").glob("*.csv"))

# The most important numbers as the study reported them: the value, or the value and both ends of its interval.
REPORTED = {
    "reproduction.square.SOE.before": [14.8],
    "reproduction.square.SOE.after": [21.9],
    "reproduction.square.SOE.gain": [7.0, 4.3, 9.8],
    "reproduction.transport.SOE.gain": [16.2, 12.8, 19.5],
    "practised_scenes.square.SOE.before": [16.0],
    "practised_scenes.square.SOE.gain": [16.5, 11.5, 21.8],
    "practised_scenes.square.SOE.minus_new": [9.5, 3.8, 15.3],
    "practised_scenes.transport.SOE.after": [53.5],
    "saved_from_the_middle.square.saved": [27],
    "saved_from_the_middle.square.saved_share": [32.5, 23.4, 43.2],
    "saved_from_the_middle.square.saved_by.fresh_noise_again": [15.7, 9.4, 25.0],
    "saved_from_the_middle.square.saved_by.one_chunk": [21.7, 14.2, 31.7],
    "saved_from_the_middle.square.lost_at_step_0": [66],
    "saved_from_the_middle.square.one_chunk_gain": [3.6, 1.2, 6.6],
    "saved_from_the_middle.transport.saved": [55],
    "saved_from_the_middle.transport.saved_share": [90.2, 80.2, 95.4],
    "saved_from_the_middle.transport.saved_by.fresh_noise_again": [68.9, 56.4, 79.1],
    "saved_from_the_middle.transport.saved_by.one_chunk": [88.5, 78.2, 94.3],
    "saved_from_the_middle.transport.one_chunk_gain": [13.9, 10.4, 17.6],
    "saved_from_the_middle.transport.one_chunk_minus_to_the_end": [-0.3, -3.1, 2.5],
    "saved_from_the_middle.transport.median_point": [120],
    "saved_from_the_middle.transport.after.fresh_noise": [0.6],
    "saved_from_the_middle.transport.after.fresh_noise_again": [2.3],
    "saved_from_the_middle.transport.after.one_chunk": [19.0],
    "saved_from_the_middle.square.lost_midway_saved_beyond.fresh_noise_again": [2],
    "saved_from_the_middle.square.lost_midway_saved_beyond.one_chunk": [10],
    "saved_from_the_middle.square.lost_at_step_0_saved_beyond.one_chunk": [3],
    "saved_from_the_middle.transport.lost_midway_saved_beyond.fresh_noise_again": [12],
    "saved_from_the_middle.transport.lost_midway_saved_beyond.one_chunk": [38],
    "repaired.lost_midway": [37],
    "repaired.saved.alone": [13],
    "repaired.saved.changed": [22],
    "skill_or_luck.square.replay_gain": [52.8, 42.4, 63.2],
    "skill_or_luck.square.same_latent_noise_gain": [39.6, 29.0, 50.5],
    "skill_or_luck.transport.replay_gain": [32.7, 26.8, 38.8],
    "skill_or_luck.transport.same_latent_noise_gain": [21.0, 15.8, 26.4],
    "transfer.moments": [34],
    "transfer.borrowed_gain": [0.2, -11.5, 12.5],
    "transfer.borrowed": [35.8],
    "transfer.fresh_there": [33.1],
    "transfer.alone_everywhere": [14.4, 10.8, 18.1],
    "transfer.by_distance.near.borrowed": [36.3, 22.9, 51.3],
    "transfer.by_distance.very_far.fresh": [24.4, 17.3, 32.4],
    "which_rescue.attempts": [14904],
    "which_rescue.score_a": [0.525, 0.493, 0.558],
    "which_rescue.score_b": [0.468, 0.435, 0.503],
    "when_to_step_in.learned.error_minus_time": [26.2, 3.6, 50.5],
    "picking.gain": [11.3, 7.3, 15.4],
    "first_loop.teacher_retries.gain": [15.5, 11.2, 19.7],
    "first_loop.equal_amount.teacher_minus_own": [-2.7, -7.3, 1.8],
    "first_loop.only_teacher": [6],
    "first_loop.solved.policy": [124],
    "first_loop.solved.teacher": [129],
    "first_loop.solved.both": [123],
    "exploring.failures.unlucky": [99],
    "exploring.failures.hard": [29],
    "exploring.perturbed.gain": [-16.9, -21.7, -12.1],
    "exploring.perturbed.unlucky": [-20.9, -26.3, -15.6],
    "exploring.path_only.gain": [-14.3, -19.0, -9.9],
    "exploring.every_other.gain": [4.0, -0.2, 8.2],
    "exploring.every_other.hard": [16.2, 6.9, 25.2],
    "exploring.noise_alone.hard": [9.7, 3.1, 15.9],
    "exploring.picking_alone.all": [17.2, 13.5, 20.7],
    "exploring.more_choice.all": [-1.0, -5.6, 3.3],
    "exploring.scorer_episodes.1500": [-4.7, -8.2, -0.9],
    "exploring.by_luck.0_to_3.every_other_minus_policy": [15.3, 6.9, 23.4],
    "exploring.by_luck.4_to_5.every_other_minus_policy": [12.8, 7.2, 18.6],
    "exploring.by_luck.6_to_7.every_other_minus_policy": [-12.7, -20.3, -4.7],
    "exploring.by_luck.8_to_10.every_other_minus_policy": [-11.6, -20.0, -3.7],
    "exploring.lead.every_other.slope": [-5.3, -7.1, -3.6],
    "exploring.lead.every_other.zero_at": [5.7, 5.0, 6.6],
    "exploring.lead.every_other_swapped.zero_at": [5.4, 4.3, 6.7],
    "exploring.rescued_within.3.policy": [81.9, 78.5, 85.2],
    "exploring.rescued_within.3.every_other_minus_policy": [6.3, 2.8, 9.8],
    "practice.base.60": [59.3, 54.8, 63.7],
    "practice.picking.60": [7.2, 3.0, 11.3],
    "practice.per_try.gain": [8.9, 4.2, 13.9],
    "practice.rescued_within.policy.20": [92],
    "practice.rescued_within.teacher.20": [97],
    "practice.never_rescued": [8],
    "practice.solved.both": [87],
    "practice.solved.only_teacher": [10],
    "practice.rounds.1.success": [71.1],
    "practice.rounds.1.gain": [11.8, 7.9, 15.7],
    "practice.rounds.2.success": [73.2],
    "practice.rounds.2.gain": [2.0, -0.6, 4.6],
    "practice.rounds.3.success": [73.6],
    "practice.rounds.3.gain": [0.4, -1.7, 2.5],
    "practice.rounds.3.spread": [1.03],
    "practice.new_scorer_minus_old": [0.5, -2.5, 3.4],
    "practice.plain.success": [69.0],
    "practice.plain.scorer_minus_plain": [2.2, -1.7, 5.9],
    "value_credit.credit_1.minus_plain": [-6.0, -9.5, -2.6],
    "value_credit.credit_2.minus_plain": [-7.7, -11.2, -4.3],
    "value_credit.auc_by_step.96": [0.626, 0.582, 0.670],
    "value_credit.lost.of_failed": [70.2, 63.8, 75.9],
    "value_credit.lost.called_good": [37.8, 35.7, 39.8],
    "value_credit.lost.of_good": [61.6, 54.1, 68.0],
    "value_credit.credit_2.good_early": [61.3, 58.0, 64.7],
    "scorer_and_motion.square.base.auc": [0.908],
    "scorer_and_motion.square.base.auc_swapped_alike": [0.903],
    "scorer_and_motion.square.base.auc_swapped_any": [0.887],
    "scorer_and_motion.apart.square.base": [35.8],
    "scorer_and_motion.apart.square.round_1": [22.5],
    "scorer_and_motion.apart.transport.base": [7.7],
    "scorer_and_motion.chosen.policy.worked.matter": [8.7],
    "scorer_and_motion.chosen.policy.worked.best": [19.0],
    "scorer_and_motion.chosen.policy.failed.best": [17.5],
    "scorer_and_motion.chosen.teacher.worked.matter": [8.9],
    "scorer_and_motion.chosen.teacher.worked.best": [75.3],
    "scorer_and_motion.chosen.teacher.failed.best": [76.8],
    "scorer_and_motion.chosen.teacher.worked.worst": [0.0],
    "surer.square.round_3_minus_base.never": [1.5, -2.3, 5.3],
    "surer.square.round_3_minus_base.always": [31.0, 24.5, 37.5],
    "surer.square.people_300_minus_round_3.never": [-8.0, -12.8, -3.3],
    "surer.square.people_300_minus_round_3.success": [9.9, 4.5, 15.3],
    "surer.square.round_3.episodes": [293],
    "surer.transport.own_retries_minus_base.never": [-6.5, -10.5, -2.5],
    "surer.transport.own_retries_minus_base.always": [15.0, 8.0, 22.0],
    "yardstick.before.success": [58.3, 53.8, 62.8],
    "yardstick.own.success": [65.8, 62.1, 69.6],
    "yardstick.shown.success": [79.1, 75.4, 82.8],
    "yardstick.own_minus_before": [7.5, 5.9, 9.1],
    "yardstick.shown_minus_own": [13.3, 8.8, 17.7],
    "yardstick.rescued": [68.8, 63.2, 74.5],
    "explained.hard.itself": [4.2, 2.1, 6.3],
    "explained.hard.every_second_plan": [13.0, 7.5, 18.5],
    "explained.hard.every_second_plan_minus_itself": [8.8, 2.6, 15.0],
    "explained.all.every_second_plan_minus_itself": [3.6, -0.4, 7.6],
    "explained.all.every_plan_minus_itself": [-8.8, -13.2, -4.5],
    "explained.by_luck.1.every_second_plan_minus_itself": [-5.7, -12.3, 0.8],
    "explained.always.own_minus_before": [6.2, 0.6, 11.8],
    "explained.never.own_minus_before": [-3.7, -8.0, 0.6],
    "explained.never.shown_minus_before": [-13.0, -18.5, -7.5],
    "explained.apart.test_scenes.before": [6.17],
    "explained.apart.test_scenes.own": [5.31],
    "explained.apart.test_scenes.shown": [7.57],
    "practised_exploring.success.own": [66.0, 62.9, 69.2],
    "practised_exploring.success.explored": [69.4, 65.0, 73.8],
    "practised_exploring.success.explored_minus_own": [3.4, 0.5, 6.2],
    "practised_exploring.gain.own": [7.7, 5.4, 10.0],
    "practised_exploring.gain.explored": [11.1, 7.6, 14.6],
    "practised_exploring.never.explored_minus_own": [-4.7, -7.4, -2.0],
    "practised_exploring.always.explored_minus_own": [2.1, -1.2, 5.4],
    "practised_exploring.rescued_within.10.explored": [75.6, 69.8, 81.4],
}


@pytest.fixture(scope="module")
def script() -> ModuleType:
    """scripts/study_report.py as a module."""
    spec = importlib.util.spec_from_file_location("study_report", ROOT / "scripts" / "study_report.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def printout(script: ModuleType) -> tuple[dict[str, dict], str]:
    """Every number under its full key, and the text the script prints. Computed once, takes a few seconds."""
    report = script.study()
    return by_key(report.tree), "\n".join(report.lines)


def by_key(tree: dict, prefix: str = "") -> dict[str, dict]:
    """The numbers of results.json under keys like 'practice.rounds.1.gain'."""
    found = {}
    for key, node in tree.items():
        if isinstance(node, dict):
            found |= {prefix + key: node} if "value" in node else by_key(node, f"{prefix}{key}.")
    return found


def rows(name: str) -> list[dict[str, str]]:
    """The rows of one table, as text."""
    with open(STUDY / "tables" / name, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


@pytest.mark.parametrize("key", REPORTED)
def test_reported_number(printout: tuple[dict[str, dict], str], key: str) -> None:
    number, (value, *interval) = printout[0][key], REPORTED[key]
    digits = {"AUC": 3, "mm": 2}.get(number["unit"], 1)
    assert number["value"] == pytest.approx(value, abs=0.5001 * 10**-digits)
    if interval:  # its ends depend a little on the random numbers
        tolerance = 0.004 if number["unit"] == "AUC" else 0.4
        assert [number["low"], number["high"]] == pytest.approx(interval, abs=tolerance)


def test_results_file_is_up_to_date(printout: tuple[dict[str, dict], str]) -> None:
    stored, fresh = by_key(json.loads((STUDY / "results.json").read_text(encoding="utf-8"))), printout[0]
    assert stored.keys() == fresh.keys()
    for key, number in fresh.items():
        assert stored[key]["value"] == pytest.approx(number["value"], abs=0.01), key


def test_readme_quotes_what_the_script_prints(printout: tuple[dict[str, dict], str]) -> None:
    quoted = re.findall(r"[+-]?\d+\.\d+(?: %| points| steps)? \[[^\]]+\]", README)
    assert len(quoted) > 25
    assert [number for number in quoted if number not in printout[1]] == []


def test_point_of_no_return_follows_from_the_measured_steps(script: ModuleType) -> None:
    """It is the first measured step from which the rate is surely below 20 %, there and at every later one."""
    episodes: dict[tuple[str, str], list[tuple[int, bool]]] = {}
    for row in rows("measured.csv"):
        lost = script.wilson(int(row["successes"]), int(row["trials"])).high < 0.2
        episodes.setdefault((row["task"], row["scene"]), []).append((int(row["step"]), lost))
    for row in rows("failures.csv"):
        backwards = sorted(episodes.pop((row["task"], row["scene"])), reverse=True)
        lost_steps = [step for step, _ in takewhile(lambda item: item[1], backwards)]
        assert int(row["point_of_no_return"]) == lost_steps[-1], row
    assert not episodes


def described(name: str) -> tuple[int, list[str], set[str]]:
    """What the README says about a table: its number of rows, its columns, and every name used in its section."""
    section = README.split(f"\n### `{name}` (")[1].split("\n#")[0]
    first_cells = [line.split("|")[1] for line in section.splitlines() if line.startswith("| `")]
    count = int(section.split(" rows)")[0].replace(",", ""))
    return count, re.findall(r"`(\w+)`", " ".join(first_cells)), set(re.findall(r"`(\w+)`", section))


def test_readme_describes_every_table() -> None:
    assert sorted(re.findall(r"^### `(\w+\.csv)`", README, flags=re.MULTILINE)) == TABLES


@pytest.mark.parametrize("name", TABLES)
def test_table_is_what_the_readme_says(name: str) -> None:
    table, (count, columns, names) = rows(name), described(name)
    assert (len(table), list(table[0])) == (count, columns)
    names |= {"square", "transport"}
    if name == "candidate_spread.csv":  # its policies on Square are those of the test episodes
        names |= described("square_tests.csv")[2]
    for column in {"task", "method", "position", "arm", "kind", "policy", "picked_by", "number"} & set(columns):
        assert {row[column] for row in table} <= names, column
    if "trials" in columns:
        assert all(0 <= int(row["successes"]) <= int(row["trials"]) for row in table)
