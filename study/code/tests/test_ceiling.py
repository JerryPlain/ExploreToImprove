"""How much perturbations differ at a state, and how well they could be ranked (selfimprove/ceiling.py).

The pooled estimate must recover a known between-candidate variance from data generated like the study's
(fresh candidates once each; candidates picked by one success, then repeated), and the perfect scorer's AUC
must be 0.5 without differences and grow with them.
"""

import numpy as np
from selfimprove import ceiling as C


def _experiment(rho, states=400, fresh=16, retest=16, seed=0):
    rng = np.random.default_rng(seed)
    means, retests = [], []
    for m in rng.uniform(0.1, 0.6, size=states):
        a, b = C.beta_params(m, rho)
        means.append((rng.random(fresh) < rng.beta(a, b, size=fresh)).mean())
        while True:  # keep a candidate that succeeded once
            p = rng.beta(a, b)
            if rng.random() < p:
                break
        retests.append((rng.random(retest) < p).mean())
    return np.array(means), np.array(retests)


def test_pooled_rho_recovers_the_between_candidate_variance():
    for rho in (0.05, 0.3):
        m, r = _experiment(rho)
        assert abs(C.pooled_rho(m, 16, r) - rho) < 0.06
    m, r = _experiment(1e-6)
    assert abs(C.pooled_rho(m, 16, r)) < 0.04


def test_within_state_auc():
    assert C.within_state_auc([0.9, 0.1, 0.5], [True, False, False]) == 1.0
    assert C.within_state_auc([0.2, 0.2], [True, False]) == 0.5
    assert C.within_state_auc([0.2, 0.3], [True, True]) is None


def test_perfect_scorer_auc_grows_with_differences():
    means = [0.2, 0.35, 0.5]
    none = C.simulate(means, 1e-6, reps=300)
    some = C.simulate(means, 0.3, reps=300)
    assert abs(none["perfect_scorer_auc"] - 0.5) < 0.02
    assert some["perfect_scorer_auc"] > 0.65
    assert some["best_of_n_rate"] > some["random_of_n_rate"] + 0.1
