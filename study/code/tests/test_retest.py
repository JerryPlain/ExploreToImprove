"""Skill or luck: which rescues are repeated and how they are compared (selfimprove/retest.py).

The stored chunks are fixed by attempt number, not by outcome; the decision pools a point's stored
chunks, averages points within a failure and failures overall, as in the example worked out by hand
(6/8 and 1/8 against 3/16 is +25 points).
"""

import numpy as np
import pandas as pd
from selfimprove import retest as R


def _attempts(index, t, position, arm, successes, tries, stored_k=None):
    return [
        {
            "split": "pool",
            "index": index,
            "t": t,
            "position": position,
            "arm": arm,
            "stored_k": stored_k,
            "r": r,
            "success": r < successes,
            "cost": 100,
        }
        for r in range(tries)
    ]


def test_stored_chunks_are_the_first_successes_by_attempt_number():
    attempts = pd.DataFrame(
        [{"split": "pool", "index": 3, "t": 40, "arm": "soe_one", "k": k, "success": k in (1, 4, 6)} for k in range(8)]
        + [
            {"split": "pool", "index": 3, "t": 0, "arm": "soe_one", "k": 0, "success": True},
            {"split": "pool", "index": 3, "t": 80, "arm": "soe_all", "k": 0, "success": True},
            {"split": "pool", "index": 3, "t": 80, "arm": "soe_one", "k": 2, "success": True},
        ]
    )
    points = pd.DataFrame(
        [
            {"split": "pool", "index": 3, "t": t, "position": p}
            for t, p in ((0, "restart"), (40, "avoid"), (80, "recover"))
        ]
    )
    chosen = R.stored_chunks(attempts, points, per_point=2)
    assert chosen[["t", "k", "position"]].values.tolist() == [[40, 1, "avoid"], [40, 4, "avoid"], [80, 2, "recover"]]


def test_decision_reproduces_the_worked_example():
    rows = (
        _attempts(1, 200, "recover", "replay", 6, 8, stored_k=1)
        + _attempts(1, 200, "recover", "replay", 1, 8, stored_k=5)
        + _attempts(1, 200, "recover", "fresh", 3, 16)
    )
    one = R.decision(pd.DataFrame(rows), "replay")
    assert one["failures"] == 1 and np.isclose(one["mean_difference"], (6 / 8 + 1 / 8) / 2 - 3 / 16)
    # a second failure with two points, no difference at one: failures are averaged after their points
    rows += (
        _attempts(2, 100, "avoid", "replay", 4, 8, stored_k=0)
        + _attempts(2, 100, "avoid", "fresh", 4, 16)
        + _attempts(2, 160, "recover", "replay", 8, 8, stored_k=3)
        + _attempts(2, 160, "recover", "fresh", 8, 16)
    )
    d = R.decision(pd.DataFrame(rows), "replay")
    second = ((4 / 8 - 4 / 16) + (8 / 8 - 8 / 16)) / 2
    assert d["failures"] == 2 and d["points"] == 3
    assert np.isclose(d["mean_difference"], ((6 / 8 + 1 / 8) / 2 - 3 / 16 + second) / 2)
    recover = R.decision(pd.DataFrame(rows), "replay", ["recover"])
    assert recover["points"] == 2 and np.isclose(recover["mean_difference"], ((6 / 8 + 1 / 8) / 2 - 3 / 16 + 0.5) / 2)


def test_decision_holds_only_with_the_interval_above_zero():
    same = []
    for i in range(20):
        same += _attempts(i, 100, "recover", "replay", 2, 8, stored_k=0) + _attempts(i, 100, "recover", "fresh", 4, 16)
    assert R.decision(pd.DataFrame(same), "replay")["decision"] == "does not hold"  # identical rates
    better = []
    for i in range(20):
        better += _attempts(i, 100, "recover", "replay", 6, 8, stored_k=0) + _attempts(
            i, 100, "recover", "fresh", 4, 16
        )
    d = R.decision(pd.DataFrame(better), "replay")
    assert d["decision"] == "holds" and not d["small"]


def test_reliability_and_pair_agreement():
    rows = (
        _attempts(1, 200, "recover", "replay", 6, 8, stored_k=1)
        + _attempts(1, 200, "recover", "replay", 1, 8, stored_k=5)
        + _attempts(1, 200, "recover", "fresh", 3, 16)
    )
    a = pd.DataFrame(rows)
    assert R.reliability(a) == {"1/8": 1, "6/8": 1}
    assert R.pair_agreement(a) == {"both": 0, "one": 1, "neither": 0}
