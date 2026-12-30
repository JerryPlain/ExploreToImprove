"""When to step in: the inputs, labels and guesses of selfimprove/where.py."""

import numpy as np
import pandas as pd
from selfimprove import where as W


def _obs(value):
    obs = {"object": np.full(41, value)}
    for i in range(2):
        for k, n in zip(W.ROBOT_KEYS, (7, 7, 7, 3, 4, 3, 3, 2, 2)):
            obs[f"robot{i}_{k}"] = np.full(n, value)
    return obs


def test_privileged_has_object_change_and_time():
    v = W.privileged(_obs(2.0), _obs(0.5), 140, 700)
    assert v.shape == (41 + 2 * 38 + 41 + 1,)
    assert np.allclose(v[-42:-1], 1.5) and v[-1] == 0.2
    assert np.allclose(W.privileged(_obs(2.0), None, 0, 700)[-42:-1], 0.0)


def test_dispersion_zero_for_equal_samples_and_per_component():
    same = np.tile(np.random.default_rng(0).normal(size=(1, 20, 20)), (8, 1, 1))
    assert np.allclose(W.dispersion(same), 0.0)
    s = same.copy()
    s[:4, :, 0] += 1.0  # first arm's x position differs between halves
    d = W.dispersion(s)
    assert np.allclose(d, [0.5 / 6, 0, 0])


def test_label_states_joins_counts_and_fills_zero():
    states = pd.DataFrame({"split": "pool", "index": [0, 0], "t": [0, 20]})
    measured = pd.DataFrame(
        {"split": ["pool"], "index": [0], "t": [0], "trials": [8], "successes": [3], "decision": ["above"]}
    )
    first = pd.DataFrame(
        {
            "split": "pool",
            "index": 0,
            "t": [20, 20, 0],
            "arm": ["soe_one", "soe_one", "reseed"],
            "success": [True, False, True],
        }
    )
    empty = pd.DataFrame(columns=["split", "index", "t", "arm", "success"])
    out = W.label_states(states, measured, first, empty, empty)
    assert out.loc[0, "measured_n"] == 8 and out.loc[1, "measured_n"] == 0
    assert out.loc[1, "soe_one_n"] == 2 and out.loc[1, "soe_one_s"] == 1 and out.loc[0, "soe_one_n"] == 0


def test_guess_frontier_needs_every_later_step_below():
    ts = np.arange(0, 140, 20)
    assert W.guess_frontier(ts, [0.5, 0.3, 0.1, 0.1, 0.1, 0.1, 0.1]) == 40
    assert W.guess_frontier(ts, [0.5, 0.1, 0.1, 0.3, 0.1, 0.1, 0.1]) == 80  # a later blip pushes it back
    assert W.guess_frontier(ts, [0.1] * 6 + [0.5]) == 700  # last not below: episode end
    assert W.guess_frontier(ts[::-1], [0.1] * 5 + [0.3, 0.5]) == 40  # order of the input does not matter


def test_time_guess_rounds_median_to_chunk():
    assert W.time_guess([0, 100, 130]) == 100
    assert W.time_guess([0, 50, 60, 200]) == 60


def test_attempt_rows_expand_counts():
    n = np.array([[3, 2], [0, 1]])
    k = np.array([[1, 2], [0, 0]])
    st, opt, y = W.attempt_rows([0, 1], n, k)
    assert len(st) == 6 and list(opt) == [0, 0, 0, 1, 1, 1] and list(y) == [1, 0, 0, 1, 1, 0]


def test_fit_w_learns_a_state_signal_for_each_option():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 3))
    p = np.stack([1 / (1 + np.exp(-3 * x[:, 0])), 1 / (1 + np.exp(3 * x[:, 0]))], 1)  # options disagree
    n = np.full((200, 2), 8)
    k = rng.binomial(8, p)
    rows = W.attempt_rows(range(150), n, k)
    for fit in (W.fit_w, W.fit_w_logistic):
        q = fit(x, rows, x[150:])
        assert np.corrcoef(q[:, 0], p[150:, 0])[0, 1] > 0.8 and np.corrcoef(q[:, 1], p[150:, 1])[0, 1] > 0.8
    q = W.fit_w(x, rows, x[150:], project=(np.array([0, 1]), 1))
    assert np.corrcoef(q[:, 0], p[150:, 0])[0, 1] > 0.8
