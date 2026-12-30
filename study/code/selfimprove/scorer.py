"""Which perturbation will work: does a scorer learned from attempts rank candidates at unseen failures?

A scorer maps (state, candidate) to the probability that the attempt succeeds. The state is the
policy's observation features; the candidate is either its first chunk with positions relative to the
current end effectors (scorer A) or SOE's perturbed latent z (scorer B). Small MLPs, trained with
cross-entropy, settings fixed in advance (below); evaluated by cross-validation over failures, on
the ranking of candidates within each state of the held-out failures. (The scorer that picks among a
policy's plans while it runs is another one: verifier.py.)
"""

import numpy as np
import torch

from selfimprove import ceiling
from selfimprove.actions import ABS_ARM
from selfimprove.frontier import bootstrap_mean

PERTURBATIONS = ("soe_one", "fresh", "same_eps", "borrowed", "borrowed_cond", "replay")
POLICY = ("reseed", "reseed_fresh")
# fixed before any result
HIDDEN, DROPOUT, WEIGHT_DECAY, LR, EPOCHS, BATCH, SEEDS, FOLDS = 256, 0.1, 1e-4, 1e-3, 60, 256, 5, 5


def relative_chunk(chunk, eef):
    """Chunk (T, arms * 10) with each arm's position made relative to its current end effector
    (``eef``: arms x 3), as the policy itself predicts positions; rotation and gripper unchanged."""
    out = np.array(chunk, dtype=np.float64, copy=True)
    for arm, pos in enumerate(np.asarray(eef)):
        out[..., arm * ABS_ARM : arm * ABS_ARM + 3] -= pos
    return out


def folds_by_failure(failure_ids, folds=FOLDS, seed=0):
    """Fold of every row: failures are shuffled and dealt into ``folds`` groups, so all states of a
    failure are in the same fold."""
    failure_ids = np.asarray(failure_ids)
    unique = np.random.default_rng(seed).permutation(np.unique(failure_ids))
    fold_of = {f: i % folds for i, f in enumerate(unique)}
    return np.array([fold_of[f] for f in failure_ids])


def shuffle_within_state(outcomes, states, seed=0):
    """Outcomes permuted within each state (a control: the ranking within states becomes noise)."""
    rng = np.random.default_rng(seed)
    out = np.array(outcomes, copy=True)
    for s in np.unique(states):
        idx = np.flatnonzero(np.asarray(states) == s)
        out[idx] = out[rng.permutation(idx)]
    return out


def _mlp(dim):
    return torch.nn.Sequential(
        torch.nn.Linear(dim, HIDDEN),
        torch.nn.ReLU(),
        torch.nn.Dropout(DROPOUT),
        torch.nn.Linear(HIDDEN, HIDDEN),
        torch.nn.ReLU(),
        torch.nn.Dropout(DROPOUT),
        torch.nn.Linear(HIDDEN, 1),
    )


def fit_predict(x_train, y_train, w_train, x_test, loss="bce", groups_train=None, seed=0):
    """Train one MLP and return its scores on ``x_test``. Inputs are standardized with the training
    rows only. ``loss``: "bce" (cross-entropy, weighted by ``w_train``) or "pairwise" (within
    ``groups_train``: every success should score above every failure of the same state)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mean, std = x_train.mean(0), x_train.std(0) + 1e-6
    xt = torch.as_tensor((x_train - mean) / std, dtype=torch.float32)
    yt = torch.as_tensor(y_train, dtype=torch.float32)
    wt = torch.as_tensor(w_train / w_train.mean(), dtype=torch.float32)
    model = _mlp(x_train.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    model.train()
    if loss == "bce":
        for _ in range(EPOCHS):
            for b in np.array_split(rng.permutation(len(xt)), max(1, len(xt) // BATCH)):
                logit = model(xt[b]).squeeze(-1)
                error = (
                    torch.nn.functional.binary_cross_entropy_with_logits(logit, yt[b], reduction="none") * wt[b]
                ).mean()
                opt.zero_grad()
                error.backward()
                opt.step()
    elif loss == "pairwise":
        groups = [np.flatnonzero(groups_train == g) for g in np.unique(groups_train)]
        groups = [g for g in groups if 0 < y_train[g].sum() < len(g)]
        for _ in range(EPOCHS):
            for gi in rng.permutation(len(groups)):
                g = groups[gi]
                s = model(xt[g]).squeeze(-1)
                pos, neg = s[yt[g] > 0.5], s[yt[g] < 0.5]
                error = torch.nn.functional.softplus(neg[None, :] - pos[:, None]).mean()
                opt.zero_grad()
                error.backward()
                opt.step()
    else:
        raise ValueError(loss)
    model.eval()
    with torch.no_grad():
        return model(torch.as_tensor((x_test - mean) / std, dtype=torch.float32)).squeeze(-1).numpy()


def cross_validated_scores(x, y, w, folds, groups, loss="bce", seeds=SEEDS, x_eval=None, folds_eval=None):
    """Scores from the models of the fold each row was held out of, averaged over ``seeds``: for the
    training rows themselves, or for other rows (``x_eval`` with their ``folds_eval``), e.g. when the
    rows used to train and the rows used to evaluate are different kinds of candidates."""
    if x_eval is None:
        x_eval, folds_eval = x, folds
    scores = np.zeros(len(x_eval))
    for f in np.unique(folds_eval):
        test, train = folds_eval == f, folds != f
        scores[test] = np.mean(
            [
                fit_predict(x[train], y[train], w[train], x_eval[test], loss, groups[train], seed=s)
                for s in range(seeds)
            ],
            axis=0,
        )
    return scores


def within_state_auc(scores, outcomes, states, failures):
    """Within-state ranking AUC per state, averaged per failure, with a 95 % bootstrap interval over
    failures. States with only successes or only failures are left out."""
    per_state = {}
    for s in np.unique(states):
        m = states == s
        auc = ceiling.within_state_auc(scores[m], outcomes[m])
        if auc is not None:
            per_state[s] = (failures[m][0], auc)
    by_failure = {}
    for f, auc in per_state.values():
        by_failure.setdefault(f, []).append(auc)
    per_failure = np.array([np.mean(v) for v in by_failure.values()])
    mean, ci = bootstrap_mean(per_failure)
    return {"auc": mean, "ci95": ci, "states": len(per_state), "failures": len(per_failure), "holds": bool(ci[0] > 0.5)}


def top_choice_gain(scores, outcomes, states, candidate_ids):
    """Mean over states of (success rate of the top-scored candidate - mean rate of the state's
    candidates); a candidate's rate pools its repeated attempts (same eps or same replayed chunk)."""
    gains = []
    for s in np.unique(states):
        m = states == s
        cand = {}
        for c, sc, o in zip(candidate_ids[m], scores[m], outcomes[m]):
            cand.setdefault(c, [[], []])
            cand[c][0].append(sc)
            cand[c][1].append(o)
        if len(cand) < 2:
            continue
        rates = {c: np.mean(v[1]) for c, v in cand.items()}
        top = max(cand, key=lambda c: np.mean(cand[c][0]))
        gains.append(rates[top] - np.mean(outcomes[m]))
    return float(np.mean(gains)) if gains else None
