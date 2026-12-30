"""How much is there to gain by picking among a policy's ten plans, and how much of it does a scorer find?

    python scripts/plan_outcomes.py --config square_lowdim --checkpoint <ckpt> \
        --rollouts <rollouts run on the probe split> --scorers <train_verifier runs> --tag pi3

After a few rounds of practice, picking gains less and less. Two reasons are possible: the plans have
become too much alike, or the scorer cannot tell which is better. This measures both, at states the
policy reaches itself.

From the policy's episodes on the probe split (scripts/rollout.py, one per initial state), ``--states``/2
failed and as many successful ones are drawn (seed 0), and in each one step where the policy predicted a
chunk, in the first half of the episode. From the state saved there, with the observation before it as the
policy's history (vec_rollout.Job), the policy's 10 plans are drawn as they are for picking (plain10,
seed stream (split id, index, t)); each is played, then the policy goes on alone to the end,
``--continuations`` times (continuation c draws every later chunk from its own seed stream, the same for
every plan). Every scorer scores the 10 plans.

Per state: the headroom, the success of the best plan minus that of the average plan (the best is picked
on the even continuations and measured on the odd ones, then the other way round, and averaged, so that
luck is not taken for the best); and per scorer, the success of the plan it likes most minus the average
plan's, and the rank correlation of its scores with the plans' success. Means over the states with 95 %
intervals from resampling the states, for all states and for those from failed and from successful
episodes.

Writes tables/branches.csv (one row per played plan and continuation), tables/scores.csv,
tables/states.csv and metrics.json. Keeps no episodes.
"""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfimprove import policy as P
from selfimprove import vec_rollout, verifier
from selfimprove.config import load_config
from selfimprove.rollout import InitialState
from selfimprove.runs import Run, episodes_table

CANDIDATES = 10
CONTINUE = 100  # continuation c draws its chunks as candidate CONTINUE + c of the state's stream


class Forced:
    """At step ``t``, the policy's 10 plans, each scorer's scores (``scorers``, only when given), and plan
    ``j`` played; at every later prediction, the policy's own chunk of continuation ``c``."""

    scale = None

    def __init__(self, t, j, c, scorers):
        self.t, self.j, self.c, self.scorers = t, j, c, scorers

    def plan(self, step, stream):
        if step == self.t:
            return [(i, "plain") for i in range(CANDIDATES)]
        return [(CONTINUE + self.c, "plain")]

    def choose(self, step, plan, cands):
        if step != self.t:
            return 0, None
        cond, targets = np.stack([c[3] for c in cands]), np.stack([c[4] for c in cands])
        scores = {name: s.score(cond, targets, np.full(len(cands), step)).tolist() for name, s in self.scorers.items()}
        return self.j, {"kind": "plain", "candidate": self.j, "scores": scores}


def draw_states(table, episodes_dir, count, seed=0):
    """Half failed and half successful episodes (fewer if there are not enough), one step each where the
    policy predicted, in the first half of the episode (not the first step: it has no history)."""
    rng = np.random.default_rng(seed)
    rows = []
    for success in (False, True):
        part = table[table.success == success]
        for row in part.iloc[np.sort(rng.permutation(len(part))[: count // 2])].itertuples():
            with open(Path(episodes_dir) / row.split / f"{row.index:04d}.pkl", "rb") as f:
                ep = pickle.load(f)["episode"]
            seg = ep.segment
            steps = [s for s, sd in enumerate(seg.seeds) if sd is not None and 0 < s <= len(seg.actions) // 2]
            t = int(rng.choice(steps))
            rows.append(
                {"index": row.index, "split_id": row.split_id, "episode_success": success, "t": t, "episode": ep}
            )
    return rows


def interval(values, reps=10000, seed=0):
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if not len(v):
        return {"mean": None, "lo": None, "hi": None, "states": 0}
    boot = v[np.random.default_rng(seed).integers(len(v), size=(reps, len(v)))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean": round(100 * v.mean(), 2), "lo": round(100 * lo, 2), "hi": round(100 * hi, 2), "states": int(len(v))}


def per_state(branches, scores):
    """Per state: the headroom, and per scorer the gain of its favourite plan and the rank correlation
    (as fractions)."""
    rows = []
    for state, b in branches.groupby("state"):
        rate = b.groupby("j").success.mean()
        even = b[b.c % 2 == 0].groupby("j").success.mean()
        odd = b[b.c % 2 == 1].groupby("j").success.mean()
        best = np.mean([odd[even.idxmax()], even[odd.idxmax()]])
        row = {
            "state": state,
            "episode_success": b.episode_success.iloc[0],
            "mean_candidate": rate.mean(),
            "best_candidate": best,
            "headroom": best - rate.mean(),
        }
        for name, s in scores[scores.state == state].groupby("scorer"):
            s = s.set_index("j").score.reindex(rate.index)
            row[f"gain_{name}"] = rate[s.idxmax()] - rate.mean()
            row[f"rank_{name}"] = spearmanr(s, rate).correlation if rate.nunique() > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(states, scorer_names):
    out = {}
    for group, part in (
        ("all", states),
        ("failed episodes", states[~states.episode_success]),
        ("successful episodes", states[states.episode_success]),
    ):
        out[group] = {
            "mean_candidate": interval(part.mean_candidate),
            "headroom": interval(part.headroom),
            **{f"gain_{n}": interval(part[f"gain_{n}"]) for n in scorer_names},
            **{f"rank_{n}": interval(part[f"rank_{n}"]) for n in scorer_names},
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--rollouts", required=True, help="the policy's episodes on the probe split (scripts/rollout.py)")
    ap.add_argument("--scorers", nargs="+", required=True, help="train_verifier runs")
    ap.add_argument("--states", type=int, default=50)
    ap.add_argument("--continuations", type=int, default=6)
    ap.add_argument("--workers", type=int, default=vec_rollout.default_count())
    ap.add_argument("--tag", required=True)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    if args.continuations < 2 or args.continuations % 2:
        raise SystemExit("--continuations must be even: the best plan is picked on one half, measured on the other")

    cfg = load_config(args.config)
    horizon = cfg["task"]["horizon"]
    table = episodes_table(args.rollouts)
    names = [Path(s).name for s in args.scorers]
    run = Run(
        cfg["task"]["name"],
        "plan_outcomes",
        args.tag,
        {
            "config": args.config,
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "rollouts": str(Path(args.rollouts).resolve()),
            "scorers": [str(Path(s).resolve()) for s in args.scorers],
            "states": args.states,
            "continuations": args.continuations,
            "candidates": CANDIDATES,
            "horizon": horizon,
            "workers": args.workers,
        },
        inputs=[args.checkpoint] + [str(Path(s) / "data" / "verifier.pt") for s in args.scorers],
        debug=args.debug,
    )
    scorers = {n: verifier.Scorer.load(Path(s) / "data" / "verifier.pt") for n, s in zip(names, args.scorers)}
    states = draw_states(table, Path(args.rollouts) / "data" / "episodes", args.states)
    print(
        f"{len(states)} states ({sum(not s['episode_success'] for s in states)} from failed episodes), "
        f"{len(states) * CANDIDATES * args.continuations} branches",
        flush=True,
    )

    jobs = []
    for n, s in enumerate(states):
        seg, t = s["episode"].segment, s["t"]
        snap = seg.snapshot(t)
        init = InitialState(model_xml=s["episode"].model_xml, state=snap.state, aux=snap.aux)
        for j in range(CANDIDATES):
            for c in range(args.continuations):
                jobs.append(
                    vec_rollout.Job(
                        key=(n, j, c),
                        init=init,
                        seed=(s["split_id"], s["index"], t),
                        horizon=horizon,
                        selector=Forced(t, j, c, scorers if j == 0 and c == 0 else {}),
                        start_step=t,
                        history=seg.obs[:t],
                    )
                )

    start = time.time()
    branches, scores = [], []
    device = torch.device(cfg["device"])
    P.make_deterministic()
    model, policy_cfg = P.load_model(args.checkpoint, device)
    with vec_rollout.EnvPool(min(args.workers, len(jobs)), vec_rollout.TaskEnv, cfg) as pool:
        for (n, j, c), ep, _ in vec_rollout.run_episodes(pool, model, policy_cfg, device, jobs, candidates=CANDIDATES):
            s, seg = states[n], ep.segment
            assert seg.chosen[0]["candidate"] == j
            branches.append(
                {
                    "state": n,
                    "index": s["index"],
                    "t": s["t"],
                    "episode_success": s["episode_success"],
                    "j": j,
                    "c": c,
                    "success": ep.success,
                    "length": seg.cost,
                }
            )
            for name, values in seg.chosen[0]["scores"].items():
                scores += [{"state": n, "scorer": name, "j": i, "score": v} for i, v in enumerate(values)]
    branches = pd.DataFrame(branches).sort_values(["state", "j", "c"])
    scores = pd.DataFrame(scores).sort_values(["state", "scorer", "j"])
    table_states = per_state(branches, scores)
    run.save_table("branches", branches)
    run.save_table("scores", scores)
    run.save_table("states", table_states)
    metrics = {
        "summary": summarize(table_states, names),
        "branches": len(branches),
        "env_steps": int(branches.length.sum()),
        "wall_seconds": time.time() - start,
    }
    run.save_metrics(metrics)
    print(json.dumps(metrics, indent=1))
    print(f"saved to {run.dir}")


if __name__ == "__main__":
    main()
