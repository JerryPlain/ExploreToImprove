"""The scorers that try to predict which rescue will work (selfimprove/scorer.py).

Positions become relative to each arm's end effector; folds never split a failure; the shuffle
control keeps each state's outcome counts; the per-failure AUC and the top-choice gain come out as
worked by hand; and a scorer trained on a planted rule ranks held-out states above chance while the
shuffled control does not.
"""

import numpy as np
from selfimprove import scorer as S


def test_relative_chunk_moves_only_positions():
    chunk = np.arange(2 * 20, dtype=float).reshape(2, 20)
    eef = np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])
    rel = S.relative_chunk(chunk, eef)
    assert np.allclose(rel[:, 0:3], chunk[:, 0:3] - eef[0]) and np.allclose(rel[:, 10:13], chunk[:, 10:13] - eef[1])
    keep = [i for i in range(20) if i not in (0, 1, 2, 10, 11, 12)]
    assert np.array_equal(rel[:, keep], chunk[:, keep])


def test_folds_keep_failures_together():
    failures = np.repeat(np.arange(23), 7)
    folds = S.folds_by_failure(failures, folds=5)
    for f in np.unique(failures):
        assert len(set(folds[failures == f])) == 1
    assert set(folds) == set(range(5))


def test_shuffle_keeps_counts_per_state():
    states = np.repeat([0, 1, 2], 10)
    y = np.array([True] * 3 + [False] * 7 + [True] * 5 + [False] * 5 + [False] * 10)
    z = S.shuffle_within_state(y, states)
    for s in range(3):
        assert z[states == s].sum() == y[states == s].sum()


def test_within_state_auc_and_top_choice_gain_by_hand():
    states = np.array([0, 0, 0, 1, 1, 2, 2])
    failures = np.array([7, 7, 7, 7, 7, 8, 8])
    y = np.array([True, False, False, False, True, True, False])
    scores = np.array([0.9, 0.1, 0.2, 0.8, 0.3, 0.5, 0.5])
    r = S.within_state_auc(scores, y, states, failures)
    # failure 7: states 0 (AUC 1) and 1 (AUC 0) -> 0.5; failure 8: one tie -> 0.5
    assert r["states"] == 3 and r["failures"] == 2 and np.isclose(r["auc"], 0.5)
    ids = np.array(["a", "b", "c", "d", "e", "f", "g"])
    # state 0: top a (1) - mean 1/3; state 1: top d (0) - 1/2; state 2: tie, first max f (1) - 1/2
    assert np.isclose(S.top_choice_gain(scores, y, states, ids), np.mean([1 - 1 / 3, 0 - 0.5, 1 - 0.5]))


def test_scorer_learns_a_planted_rule_across_failures():
    rng = np.random.default_rng(0)
    n_fail, per_fail, per_state = 30, 3, 12
    states = np.repeat(np.arange(n_fail * per_fail), per_state)
    failures = states // per_fail
    x_state = rng.normal(size=(n_fail * per_fail, 4))[states]
    x_cand = rng.normal(size=(len(states), 3))
    p = 1 / (1 + np.exp(-(2.5 * x_cand[:, 0] + x_state[:, 0])))  # good candidates: high first feature
    y = rng.random(len(states)) < p
    x = np.hstack([x_state, x_cand])
    folds = S.folds_by_failure(failures, folds=3)
    w = np.ones(len(y))
    learned = S.within_state_auc(
        S.cross_validated_scores(x, y.astype(float), w, folds, states, seeds=1), y, states, failures
    )
    noise = S.shuffle_within_state(y, states)
    control = S.within_state_auc(
        S.cross_validated_scores(x, noise.astype(float), w, folds, states, seeds=1), y, states, failures
    )
    assert learned["holds"] and learned["auc"] > 0.7
    assert abs(control["auc"] - 0.5) < 0.1
