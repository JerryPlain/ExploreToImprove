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
    "saved_from_the_middle.square.saved": [27],
    "saved_from_the_middle.square.saved_share": [32.5, 23.4, 43.2],
    "saved_from_the_middle.square.lost_at_step_0": [66],
    "saved_from_the_middle.square.one_chunk_gain": [3.6, 1.2, 6.6],
    "saved_from_the_middle.transport.saved": [55],
    "saved_from_the_middle.transport.saved_share": [90.2, 80.2, 95.4],
    "saved_from_the_middle.transport.one_chunk_gain": [13.9, 10.4, 17.6],
    "saved_from_the_middle.transport.median_point": [120],
    "saved_from_the_middle.transport.after.fresh_noise": [0.6],
    "saved_from_the_middle.transport.after.one_chunk": [19.0],
    "skill_or_luck.square.replay_gain": [52.8, 42.4, 63.2],
    "skill_or_luck.square.same_latent_noise_gain": [39.6, 29.0, 50.5],
    "skill_or_luck.transport.replay_gain": [32.7, 26.8, 38.8],
    "skill_or_luck.transport.same_latent_noise_gain": [21.0, 15.8, 26.4],
    "transfer.moments": [34],
    "transfer.borrowed_gain": [0.2, -11.5, 12.5],
    "which_rescue.attempts": [14904],
    "which_rescue.score_a": [0.525, 0.493, 0.558],
    "which_rescue.score_b": [0.468, 0.435, 0.503],
    "when_to_step_in.learned.error_minus_time": [26.2, 3.6, 50.5],
    "picking.gain": [11.3, 7.3, 15.4],
    "first_loop.teacher_retries.gain": [15.5, 11.2, 19.7],
    "first_loop.equal_amount.teacher_minus_own": [-2.7, -7.3, 1.8],
    "first_loop.only_teacher": [6],
    "practice.base.60": [59.3, 54.8, 63.7],
    "practice.picking.60": [7.2, 3.0, 11.3],
    "practice.per_try.gain": [8.9, 4.2, 13.9],
    "practice.rescued_within.policy.20": [92],
    "practice.rescued_within.teacher.20": [97],
    "practice.never_rescued": [8],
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
    "surer.square.round_3_minus_base.never": [1.5, -2.3, 5.3],
    "surer.square.round_3_minus_base.always": [31.0, 24.5, 37.5],
    "surer.square.people_300_minus_round_3.never": [-8.0, -12.8, -3.3],
    "surer.square.people_300_minus_round_3.success": [9.9, 4.5, 15.3],
    "surer.square.round_3.episodes": [293],
    "surer.transport.own_retries_minus_base.never": [-6.5, -10.5, -2.5],
    "surer.transport.own_retries_minus_base.always": [15.0, 8.0, 22.0],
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
