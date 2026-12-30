"""Question 5: can one predict when to step in? Does a learned model find the point of no return of an
unseen failure better than the clock alone?

    python scripts/predict_moment.py --data runs/transport/moment_data/<run> --tag r0_soe_s233

    time only     every held-out failure gets the training failures' median frontier
    learned       a model W on what a real robot has: the policy's observation features, SOE's mu and
                  sigma, the time, the disagreement of 8 sampled chunks; the rule is about this one
    true state    W on the simulator's true state, as an upper bound

Cross-validation over failures (5 folds, as in predict_rescue.py); W is trained on every attempt of the
training failures (continue: the policy alone with a fresh seed; perturb: one chunk perturbed) and
guesses each held-out failure's frontier from its predicted continue rate at every chunk boundary
(where.guess_frontier). Further models under the same split are only reported: logistic regressions, the
disagreement alone, a small rule (time and disagreement), the features projected to 8 dimensions, and a
binary target ("not yet past the frontier", at every chunk boundary) in place of the attempts' outcomes
(W's own target already is the measured success rate). No attempt is run.

Writes tables/localization.csv (every failure's frontier and the guesses), data/predictions.npz and
metrics.json (errors in steps, and their differences with 95 % intervals over failures).
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfimprove import frontier as F
from selfimprove import where as W
from selfimprove.config import load_config
from selfimprove.runs import Run
from selfimprove.scorer import FOLDS, SEEDS, folds_by_failure

TAU_GRID = np.round(np.arange(0.05, 0.51, 0.05), 2)  # reported only: the threshold chosen on training failures
LEARNED, TRUE_STATE = "learned", "true state"


def _concat(paths, name):
    return pd.concat([pd.read_csv(Path(p) / "tables" / f"{name}.csv") for p in paths], ignore_index=True)


def localize(states, p, failures, tau, horizon):
    """Guessed frontier of each failure in ``failures`` from predicted continue rates ``p``."""
    return {
        f: W.guess_frontier(states.t[states["index"] == f], p[(states["index"] == f).to_numpy()], tau, horizon)
        for f in failures
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="run of moment_data.py")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--limit", type=int, help="dry runs only: at most this many failures")
    args = ap.parse_args()
    if args.limit and not args.debug:
        raise SystemExit("--limit is for dry runs (--debug) only")

    torch.set_num_threads(min(16, os.cpu_count()))  # more threads are several times slower for so small a model
    dc = yaml.safe_load((Path(args.data) / "config.yaml").read_text())
    states = pd.read_csv(Path(args.data) / "tables" / "states.csv")
    z = np.load(Path(args.data) / "data" / "moment_data.npz")
    keep = states["index"].isin(sorted(states["index"].unique())[: args.limit]) if args.limit else states.t >= 0
    states, idx = states[keep].reset_index(drop=True), np.flatnonzero(keep.to_numpy())
    horizon, chunk = dc["horizon"], dc["chunk"]
    t = (states.t.to_numpy() / horizon)[:, None]
    disp = z["dispersion"][idx]
    x_learned = np.hstack([z["cond"][idx], z["mu"][idx], z["sigma"][idx], t, disp])
    encoder_cols = np.arange(z["cond"].shape[1])
    n, k = W.option_counts(states, _concat(dc["frontier"], "attempts"))
    failure_of = states["index"].to_numpy()
    failures = np.array(sorted(states["index"].unique()))
    fold = dict(zip(failures, folds_by_failure(failures)))
    frontier = states.groupby("index").frontier.first()
    seeds = SEEDS

    variants = {  # name: (inputs, fit, options of fit, target)
        LEARNED: (x_learned, W.fit_w, {}, "attempts"),
        TRUE_STATE: (z["privileged"][idx], W.fit_w, {}, "attempts"),
        "learned, logistic": (x_learned, W.fit_w_logistic, {}, "attempts"),
        "true state, logistic": (z["privileged"][idx], W.fit_w_logistic, {}, "attempts"),
        "disagreement only, logistic": (disp, W.fit_w_logistic, {}, "attempts"),
        "small rule (time + disagreement), logistic": (np.hstack([t, disp]), W.fit_w_logistic, {}, "attempts"),
        "time only, logistic": (t, W.fit_w_logistic, {}, "attempts"),
        "learned, features projected to 8": (x_learned, W.fit_w, {"project": (encoder_cols, 8)}, "attempts"),
        "learned, binary target": (x_learned, W.fit_w, {}, "binary"),
    }
    run = Run(
        load_config(dc["config"])["task"]["name"],
        "predict_moment",
        args.tag,
        {
            "data": args.data,
            "folds": FOLDS,
            "seeds": seeds,
            "tau": W.TAU,
            "binary_tau": W.BINARY_TAU,
            "tau_grid": TAU_GRID.tolist(),
            "variants": list(variants),
            "failures": int(len(failures)),
        },
        debug=args.debug,
    )

    pred = {v: np.zeros((len(states), 2)) for v in variants}
    loc = pd.DataFrame({"index": failures, "frontier": frontier.loc[failures].to_numpy()})
    loc["fold"] = loc["index"].map(fold)
    chosen_tau = {v: {} for v in variants}
    for f_id in range(FOLDS):
        test_f = failures[[fold[f] == f_id for f in failures]]
        train_f = failures[[fold[f] != f_id for f in failures]]
        if len(test_f) == 0:
            continue
        train_states = np.flatnonzero(np.isin(failure_of, train_f))
        test_mask = np.isin(failure_of, test_f)
        loc.loc[loc["index"].isin(test_f), "time only"] = W.time_guess(frontier.loc[train_f], chunk)
        rows = W.attempt_rows(train_states, n, k)
        not_past = (~states.past_frontier.to_numpy()).astype(float)
        binary_rows = (train_states, np.zeros(len(train_states), dtype=int), not_past[train_states])
        for v, (x, fit, opts, target) in variants.items():
            r = rows if target == "attempts" else binary_rows
            reps = seeds if fit is W.fit_w else 1
            p = np.mean([fit(x, r, x, seed=s, **opts) for s in range(reps)], axis=0)
            pred[v][test_mask] = p[test_mask]
            tau = W.BINARY_TAU if target == "binary" else W.TAU
            guesses = localize(states, p[:, 0], test_f, tau, horizon)
            loc.loc[loc["index"].isin(test_f), v] = loc.loc[loc["index"].isin(test_f), "index"].map(guesses)
            if target == "attempts":  # threshold chosen on the training failures (in-sample predictions)
                err = [
                    np.mean(
                        [abs(g - frontier[f]) for f, g in localize(states, p[:, 0], train_f, tau_c, horizon).items()]
                    )
                    for tau_c in TAU_GRID
                ]
                best = float(TAU_GRID[int(np.argmin(err))])
                chosen_tau[v][f_id] = best
                g = localize(states, p[:, 0], test_f, best, horizon)
                loc.loc[loc["index"].isin(test_f), f"{v} | chosen tau"] = loc.loc[
                    loc["index"].isin(test_f), "index"
                ].map(g)
            print(f"fold {f_id}: {v}", flush=True)

    guess_cols = [c for c in loc.columns if c not in ("index", "frontier", "fold")]
    err = {c: (loc[c] - loc.frontier).abs().to_numpy() for c in guess_cols}

    def diff(a, b):
        mean, ci = F.bootstrap_mean(err[a] - err[b])
        return {"mean": mean, "ci95": ci, "holds": bool(ci[1] < 0)}

    metrics = {
        "failures": int(len(failures)),
        "mean_error_steps": {c: float(e.mean()) for c, e in err.items()},
        "median_error_steps": {c: float(np.median(e)) for c, e in err.items()},
        "learned_minus_time": diff(LEARNED, "time only"),  # the rule: surely below 0
        "true_state_minus_time": diff(TRUE_STATE, "time only"),
        "learned_minus_true_state": diff(LEARNED, TRUE_STATE),
        "each_minus_time": {c: diff(c, "time only") for c in guess_cols if c != "time only"},
        "chosen_tau": chosen_tau,
    }

    measured = (states.measured_n > 0).to_numpy()
    past = states.past_frontier.to_numpy()[measured]
    metrics["pooled_auc_past_frontier"] = {
        "time (step)": float(roc_auc_score(past, states.t.to_numpy()[measured])),
        **{v: float(roc_auc_score(past, -pred[v][measured, 0])) for v in variants},
    }

    pert = (n[:, 1] > 0) & (n[:, 0] > 0)
    gain = k[pert, 1] / n[pert, 1] - k[pert, 0] / n[pert, 0]
    metrics["gain"] = {"states": int(pert.sum())}
    for v, (_, _, _, target) in variants.items():
        if target != "attempts":
            continue
        g = pred[v][pert, 1] - pred[v][pert, 0]
        within = []
        for f in np.unique(failure_of[pert]):
            m = failure_of[pert] == f
            if m.sum() >= 3 and np.ptp(gain[m]) > 0 and np.ptp(g[m]) > 0:
                within.append(spearmanr(g[m], gain[m]).correlation)
        metrics["gain"][v] = {
            "pearson": float(np.corrcoef(g, gain)[0, 1]),
            "within_failure_spearman": float(np.mean(within)) if within else None,
            "failures_ranked": len(within),
        }

    run.save_table("localization", loc)
    np.savez_compressed(run.data / "predictions.npz", **{v: p for v, p in pred.items()}, state=states.state.to_numpy())
    run.save_metrics(metrics)
    print(
        json.dumps(
            {k_: metrics[k_] for k_ in ("mean_error_steps", "learned_minus_time", "true_state_minus_time")},
            indent=1,
            default=float,
        )
    )
    print(f"saved to {run.dir}")


if __name__ == "__main__":
    main()
