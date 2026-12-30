"""The best possible scorer: how well can perturbations be ranked at a state, given one outcome each?

At a state, freshly drawn candidates have true success rates p with mean m. How much p varies
between candidates is read off the repeated rescues (scripts/repeat_rescues.py): the stored candidates
were picked because they succeeded once, so when repeated they succeed at
E[p | success] = E[p^2] / m = m + var / m, and

    var = m * (rate of the repetitions - m).

Expressed as a share of the binomial variance, rho = var / (m (1 - m)), it is pooled over states (a
single state's estimate is too noisy). With p ~ Beta(m, rho) at every state, a perfect scorer
(one that knows p) ranks single outcomes with an expected within-state AUC that is computed by
simulation, as is the gain of picking the best of N candidates over a random one.
"""

import numpy as np


def pooled_rho(mean_hat, n_mean, retest_hat):
    """Share of the binomial variance that is between candidates, pooled over states.

    ``mean_hat``: per state, the success rate of fresh candidates from ``n_mean`` attempts;
    ``retest_hat``: per state, the success rate of the candidates picked by one success, retested.
    m^2 is estimated without the bias of a squared noisy rate."""
    m = np.asarray(mean_hat, dtype=float)
    r = np.asarray(retest_hat, dtype=float)
    n = np.asarray(n_mean, dtype=float)
    m2 = m**2 - m * (1 - m) / (n - 1)  # unbiased for the squared mean
    var = (m * r - m2).sum()
    binom = (m - m2).sum()  # sum of m (1 - m), unbiased
    return float(var / binom) if binom > 0 else float("nan")


def beta_params(m, rho):
    """Beta(a, b) with mean m and variance rho * m * (1 - m)."""
    rho = min(max(rho, 1e-6), 1 - 1e-6)
    s = 1 / rho - 1
    return m * s, (1 - m) * s


def within_state_auc(scores, outcomes):
    """AUC of ``scores`` for single binary ``outcomes`` at one state (ties count half); None if the
    state has only successes or only failures."""
    scores, outcomes = np.asarray(scores, dtype=float), np.asarray(outcomes, dtype=bool)
    pos, neg = scores[outcomes], scores[~outcomes]
    if not len(pos) or not len(neg):
        return None
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0) + 0.5 * (diff == 0)).mean())


def simulate(means, rho, candidates=16, best_of=8, reps=200, seed=0):
    """Expected within-state AUC of a perfect scorer, and the success of the best of ``best_of``
    candidates against a random one, with p ~ Beta(m, rho) at states of the given means."""
    rng = np.random.default_rng(seed)
    aucs, best, rand = [], [], []
    for _ in range(reps):
        for m in means:
            if not 0 < m < 1:
                continue
            a, b = beta_params(m, rho)
            p = rng.beta(a, b, size=candidates)
            auc = within_state_auc(p, rng.random(candidates) < p)
            if auc is not None:
                aucs.append(auc)
            q = rng.beta(a, b, size=best_of)
            best.append(q.max())
            rand.append(q.mean())
    return {
        "perfect_scorer_auc": float(np.mean(aucs)),
        "best_of_n_rate": float(np.mean(best)),
        "random_of_n_rate": float(np.mean(rand)),
        "best_of_n": best_of,
        "candidates": candidates,
    }
