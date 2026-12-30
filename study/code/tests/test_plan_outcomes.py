"""What picking among plans could gain (scripts/plan_outcomes.py), on made-up outcomes."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

path = Path(__file__).resolve().parents[1] / "scripts" / "plan_outcomes.py"
spec = importlib.util.spec_from_file_location("plan_outcomes", path)
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)


def branches(rates, continuations=6):
    """Candidate j succeeds in the first rates[j] * continuations continuations."""
    return pd.DataFrame(
        [
            {"state": 0, "episode_success": False, "j": j, "c": c, "success": c < r * continuations}
            for j, r in enumerate(rates)
            for c in range(continuations)
        ]
    )


def test_headroom_is_measured_on_the_continuations_not_used_to_pick():
    # every candidate succeeds in half of the continuations, but on different halves: the best on the
    # even continuations fails on the odd ones, so there is no headroom, though the raw maximum is 1/2 above 0
    rows = [
        {"state": 0, "episode_success": True, "j": j, "c": c, "success": (c % 2 == 0) == (j % 2 == 0)}
        for j in range(10)
        for c in range(6)
    ]
    scores = pd.DataFrame([{"state": 0, "scorer": "s", "j": j, "score": float(j)} for j in range(10)])
    row = C.per_state(pd.DataFrame(rows), scores).iloc[0]
    assert row.mean_candidate == 0.5 and row.headroom == -0.5


def test_a_scorer_that_knows_the_rates_gets_the_headroom():
    rates = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 1.0])
    scores = pd.DataFrame(
        [
            {"state": 0, "scorer": s, "j": j, "score": v}
            for s, vals in (("oracle", rates), ("reversed", -rates))
            for j, v in enumerate(vals)
        ]
    )
    row = C.per_state(branches(rates), scores).iloc[0]
    assert np.isclose(row.headroom, 0.9) and np.isclose(row.gain_oracle, 0.9) and np.isclose(row.gain_reversed, -0.1)
    assert row.rank_oracle > 0.5 > row.rank_reversed
