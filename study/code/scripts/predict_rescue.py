"""Question 4: can one predict which perturbation will work, at failures the scorer has not seen?

    python scripts/predict_rescue.py --data runs/transport/rescue_data/<run> --tag r0_soe_s233

Scorers (selfimprove/scorer.py) are trained on all perturbation candidates (fresh, borrowed, and the
pre-selected same-eps and replay ones) and evaluated only on randomly drawn ones ("soe_one", "fresh" and
the borrowed latent noise), by cross-validation over failures (5 folds, 5 seeds):

    A        state (the policy's observation features) + first chunk, positions relative to the end
             effectors                                                                    the rule
    B        state + SOE's perturbed latent z                                             the rule
    A, B     the same with a pairwise ranking loss within states                          reported
    A+policy A also trained on the policy's own chunks, reweighted to equal total weight  reported
    eps only the latent noise alone, no state                                             control
    shuffled A and B trained on outcomes shuffled within states                           control

Writes tables/scores.csv (every evaluated attempt and its scores) and metrics.json (the within-state
AUC per scorer with its interval, whether it is surely above 0.5, and the top-choice gain). No attempt is
run; CPU only.
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfimprove import scorer as S
from selfimprove.config import load_config
from selfimprove.runs import Run

EVALUATED = ("soe_one", "fresh", "borrowed", "borrowed_cond")  # randomly drawn candidates


def load(data, limit=None):
    """The data of rescue_data.py as arrays: features of A, B and eps only, outcomes, and per
    attempt its state, failure, fold over failures, kind, and candidate id (repeats of one eps or
    one replayed chunk at a state share an id); and the end-effector positions at every state."""
    data = Path(data)
    dc = yaml.safe_load((data / "config.yaml").read_text())
    attempts = pd.read_csv(data / "tables" / "attempts.csv")
    states = pd.read_csv(data / "tables" / "states.csv")
    arrays = dict(np.load(data / "data" / "rescue_data.npz"))
    if limit:
        keep = sorted(attempts["index"].unique())[:limit]
        attempts = attempts[attempts["index"].isin(keep)]

    # end-effector positions at every state, from the recorded episode (each episode read once: a
    # read takes about 2 s, and the states come from far fewer episodes)
    eef, episodes = {}, {}
    for st in states.itertuples():
        if (st.split, st.index) not in episodes:
            with open(Path(dc["rollouts_run"]) / "data" / "episodes" / st.split / f"{st.index:04d}.pkl", "rb") as f:
                episodes[(st.split, st.index)] = pickle.load(f)["episode"].segment.obs
        obs = episodes[(st.split, st.index)][st.t]
        eef[st.state] = np.stack([obs[f"robot{i}_eef_pos"] for i in range(2) if f"robot{i}_eef_pos" in obs])

    idx = attempts.index.to_numpy()
    st = attempts.state.to_numpy()
    cond = arrays["state_cond"][st]
    chunk = np.stack([S.relative_chunk(arrays["chunk"][i], eef[s]).ravel() for i, s in zip(idx, st)])
    stored = attempts.arm.isin(["same_eps", "replay"])
    ids = np.where(
        attempts.arm.isin(["borrowed", "borrowed_cond"]),
        attempts.state.astype(str) + "_" + attempts.arm,
        np.where(
            stored,
            attempts.state.astype(str) + "_" + attempts.arm + "_" + attempts.stored_k.astype(str),
            attempts.index.astype(str),
        ),
    )
    return {
        "dc": dc,
        "attempts": attempts,
        "features": {
            "A": np.hstack([cond, chunk]),
            "B": np.hstack([cond, arrays["z"][idx]]),
            "eps": arrays["eps"][idx],
        },
        "y": attempts.success.to_numpy().astype(float),
        "state": st,
        "failure": attempts["index"].to_numpy(),
        "fold": S.folds_by_failure(attempts["index"].to_numpy()),
        "perturb": attempts.arm.isin(S.PERTURBATIONS).to_numpy(),
        "policy": attempts.arm.isin(S.POLICY).to_numpy(),
        "evaluated": attempts.arm.isin(EVALUATED).to_numpy(),
        "id": ids,
        "eef": eef,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="run of rescue_data.py")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--limit", type=int, help="dry runs only: at most this many failures")
    ap.add_argument("--seeds", type=int, help="dry runs only: models per fold")
    args = ap.parse_args()
    if (args.limit or args.seeds) and not args.debug:
        raise SystemExit("--limit and --seeds are for dry runs (--debug) only")
    seeds = args.seeds or S.SEEDS

    d = load(args.data, args.limit)
    dc, attempts, features, y = d["dc"], d["attempts"], d["features"], d["y"]
    st, failures, folds = d["state"], d["failure"], d["fold"]
    perturb, policy, evaluated, ids = d["perturb"], d["policy"], d["evaluated"], d["id"]
    data = Path(args.data)

    cfg = load_config(dc["config"])
    run = Run(
        cfg["task"]["name"],
        "predict_rescue",
        args.tag,
        {
            "data": str(data),
            "seeds": seeds,
            "folds": S.FOLDS,
            "hidden": S.HIDDEN,
            "dropout": S.DROPOUT,
            "weight_decay": S.WEIGHT_DECAY,
            "lr": S.LR,
            "epochs": S.EPOCHS,
            "batch": S.BATCH,
            "evaluated": list(EVALUATED),
            "failures": int(len(np.unique(failures))),
        },
        debug=args.debug,
    )

    def scores_of(feature, rows, labels, weights, loss="bce"):
        x = features[feature]
        return S.cross_validated_scores(
            x[rows],
            labels[rows],
            weights[rows],
            folds[rows],
            st[rows],
            loss=loss,
            seeds=seeds,
            x_eval=x[evaluated],
            folds_eval=folds[evaluated],
        )

    ones = np.ones(len(y))
    balanced = np.where(policy, perturb.sum() / max(policy.sum(), 1), 1.0)
    shuffled = S.shuffle_within_state(y, st).astype(float)
    variants = {
        "A": ("A", perturb, y, ones, "bce"),
        "B": ("B", perturb, y, ones, "bce"),
        "A pairwise": ("A", perturb, y, ones, "pairwise"),
        "B pairwise": ("B", perturb, y, ones, "pairwise"),
        "A+policy": ("A", perturb | policy, y, balanced, "bce"),
        "eps only": ("eps", perturb, y, ones, "bce"),
        "A shuffled": ("A", perturb, shuffled, ones, "bce"),
        "B shuffled": ("B", perturb, shuffled, ones, "bce"),
    }
    out = attempts[evaluated][["index", "state", "t", "position", "arm", "success"]].copy()
    metrics = {
        "evaluated_attempts": int(evaluated.sum()),
        "evaluated_states": int(len(np.unique(st[evaluated]))),
        "trained_attempts": int(perturb.sum()),
        "scorers": {},
    }
    for name, (feature, rows, labels, weights, loss) in variants.items():
        s = scores_of(feature, rows, labels, weights, loss)
        out[name] = s
        r = S.within_state_auc(s, y[evaluated] > 0.5, st[evaluated], failures[evaluated])
        r["top_choice_gain"] = S.top_choice_gain(s, y[evaluated] > 0.5, st[evaluated], ids[evaluated])
        for pos in ("avoid", "recover", "restart"):
            m = attempts[evaluated].position.to_numpy() == pos
            if m.any():
                r[f"auc_{pos}"] = S.within_state_auc(
                    s[m], y[evaluated][m] > 0.5, st[evaluated][m], failures[evaluated][m]
                )["auc"]
        metrics["scorers"][name] = r
        print(
            name,
            {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "ci95"},
            r["ci95"],
            flush=True,
        )
    metrics["decisions"] = {k: metrics["scorers"][k]["holds"] for k in ("A", "B")}
    run.save_table("scores", out)
    run.save_metrics(metrics)
    print(json.dumps(metrics["decisions"]))
    print(f"saved to {run.dir}")


if __name__ == "__main__":
    main()
