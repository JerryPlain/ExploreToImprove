"""Question 13, first step: does the scorer see during an attempt how it will end?

    python scripts/value_within_episode.py --reruns <reruns runs> --scorer <train_verifier run> --tag pi0

To give credit to the good parts of an attempt (scripts/label_segments.py), the scorer's prediction is
used as a value V: a part is good if V rises over it. That is only as good as V is inside an episode, and
a scorer can have a high AUC just by telling easy scenes from hard ones. Retries of one failure start from
the same initial state, so the scene is equally hard for all of them; if V is higher in the retries that
later succeed, it can only be because of what happened in between.

Every chunk the policy predicted in the retries is scored (from the recorded encoder output, the chunk
and the step, as in training). At every step t where chunks start, within each scene with at least one
later success and one later failure among the retries still running at t, the AUC of V(s_t) for later
success; averaged over those scenes, with a 95 % interval from resampling the scenes. At t = 0 all retries
of a scene share the state but not the chunk, so the AUC there is what the chunk alone tells (about
0.5 if the scorer ignores the actions).

The rule, fixed before the results: at step 96 the interval's lower bound is above 0.6.

Writes tables/values.csv (one row per chunk), tables/auc.csv (one row per step) and metrics.json.
Simulates nothing.
"""

import argparse
import multiprocessing as mp
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfimprove import verifier as V
from selfimprove.ceiling import within_state_auc
from selfimprove.config import load_config
from selfimprove.runs import Run

RULE_STEP, RULE_LOWER = 96, 0.6


def _chunks(job):
    path, index, attempt, success = job
    with open(path, "rb") as f:
        seg = pickle.load(f)["episode"].segment
    cond, targets, steps, _ = V.segment_samples(seg)
    return cond, targets, steps, index, attempt, success


def within_scene_auc(values, reps=10000, seed=0):
    """Per step: the mean over scenes of the within-scene AUC of V for later success (scenes with both
    outcomes among the episodes running at that step), with a 95 % interval from resampling scenes."""
    rows = []
    rng = np.random.default_rng(seed)
    for t, at in values.groupby("t"):
        per_scene = [within_state_auc(s.value, s.success) for _, s in at.groupby("index")]
        per_scene = np.array([a for a in per_scene if a is not None])
        if not len(per_scene):
            continue
        boot = per_scene[rng.integers(len(per_scene), size=(reps, len(per_scene)))].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append(
            {
                "t": int(t),
                "auc": float(per_scene.mean()),
                "lo": float(lo),
                "hi": float(hi),
                "scenes": len(per_scene),
                "episodes": len(at),
            }
        )
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reruns", nargs="+", required=True, help="reruns runs of one policy (scripts/rerun_failures.py)")
    ap.add_argument("--scorer", required=True, help="train_verifier run")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, help="dry runs only: the first LIMIT failures")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    if args.limit and not args.debug:
        raise SystemExit("--limit is for dry runs (--debug) only")

    jobs = []
    for r in args.reruns:
        table = pd.read_csv(Path(r) / "tables" / "reruns.csv")
        for row in table.itertuples():
            jobs.append(
                (
                    Path(r) / "data" / "episodes" / f"{row.index:04d}_t{row.attempt}.pkl",
                    row.index,
                    row.attempt,
                    bool(row.success),
                )
            )
    if args.limit:
        keep = sorted({j[1] for j in jobs})[: args.limit]
        jobs = [j for j in jobs if j[1] in keep]
    cfg = load_config(yaml.safe_load((Path(args.reruns[0]) / "config.yaml").read_text())["config"])
    run = Run(
        cfg["task"]["name"],
        "value_within_episode",
        args.tag,
        {
            "reruns": [str(Path(r).resolve()) for r in args.reruns],
            "scorer": str(Path(args.scorer).resolve()),
            "rule_step": RULE_STEP,
            "rule_lower": RULE_LOWER,
        },
        inputs=[str(Path(args.scorer) / "data" / "verifier.pt")],
        debug=args.debug,
    )
    scorer = V.Scorer.load(Path(args.scorer) / "data" / "verifier.pt")

    parts = []
    with mp.Pool(max(1, args.workers)) as pool:
        for cond, targets, steps, index, attempt, success in pool.imap(_chunks, jobs, chunksize=8):
            value = np.concatenate(
                [
                    scorer.score(cond[i : i + 4096], targets[i : i + 4096], steps[i : i + 4096])
                    for i in range(0, len(steps), 4096)
                ]
            )
            parts.append(
                pd.DataFrame({"index": index, "attempt": attempt, "success": success, "t": steps, "value": value})
            )
    values = pd.concat(parts, ignore_index=True)
    table = within_scene_auc(values)
    rule = table[table.t == RULE_STEP].iloc[0]
    run.save_table("values", values)
    run.save_table("auc", table)
    metrics = {
        "episodes": len(jobs),
        "scenes": int(values["index"].nunique()),
        "chunks": len(values),
        "rule": {
            "step": RULE_STEP,
            "auc": round(rule.auc, 4),
            "lo": round(rule.lo, 4),
            "hi": round(rule.hi, 4),
            "scenes": int(rule.scenes),
            "met": bool(rule.lo > RULE_LOWER),
        },
        "at_step_0": table[table.t == 0].iloc[0][["auc", "lo", "hi", "scenes"]].round(4).to_dict(),
    }
    run.save_metrics(metrics)
    print(table.to_string(index=False, float_format="%.3f"))
    print(metrics)
    print(f"saved to {run.dir}")


if __name__ == "__main__":
    main()
