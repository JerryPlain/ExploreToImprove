"""Question 13, second step: call every segment of a policy's retries good or bad, by the scorer's value.

    python scripts/label_segments.py --reruns <reruns runs> --scorer <train_verifier run> --tag credit_1
    python scripts/label_segments.py --reruns <reruns runs> --scorer <train_verifier run> --margin 0.015 --tag credit_2

The attempts are those behind the plain retries (scripts/subset_reruns.py --first): every failure is
tried in the order of its attempts until its first success. There only that success is learned from;
here all of these attempts are labelled, the failed ones too, and a failure never rescued gives all its
attempts. A segment goes from one chunk the policy predicted to the next, here 8 steps. Its advantage is
the change of the scorer's value across it, A_t = V(s_{t+8}) - V(s_t), with the real outcome (1 or 0) after
the last segment; the scorer sees the recorded encoder output, the chunk and the step, as in its training.
A > 0 is good, everything else bad, and every step takes its segment's label. With ``--margin m`` only
clear segments are labelled, A > m good and A < -m bad, the rest is unknown: where the value is flat, e.g.
after a failure, the sign of A is noise.

Writes data/labels.pkl (per episode: its file and the label of every step, for scripts/train_policy.py
--labelled), tables/segments.csv (one row per segment) and metrics.json (counts, and the environment steps
of the attempts).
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from selfimprove import verifier as V
from selfimprove.config import load_config
from selfimprove.diffusion_policy import BAD, GOOD, UNKNOWN
from selfimprove.runs import Run
from subset_reruns import used_attempts


def advantages(values, success):
    """The advantage of each segment: the next segment's value minus this one's, the outcome after
    the last."""
    values = np.asarray(values, dtype=float)
    return np.append(values[1:], float(success)) - values


def segment_labels(adv, margin=0.0):
    """GOOD or BAD per segment; with a margin, UNKNOWN where |A| <= margin."""
    adv = np.asarray(adv, dtype=float)
    if margin <= 0:
        return np.where(adv > 0, GOOD, BAD)
    return np.where(adv > margin, GOOD, np.where(adv < -margin, BAD, UNKNOWN))


def step_labels(starts, adv, length, margin=0.0):
    """The label of every step: that of the segment it lies in (segments start at ``starts``)."""
    seg = np.searchsorted(np.asarray(starts), np.arange(length), side="right") - 1
    if seg.min() < 0:
        raise ValueError("the first segment must start at the episode's first step")
    return segment_labels(adv, margin)[seg]


def _read(job):
    path, index, attempt, success = job
    with open(path, "rb") as f:
        seg = pickle.load(f)["episode"].segment
    cond, targets, steps, _ = V.segment_samples(seg)
    return path, index, attempt, success, len(seg.actions), cond, targets, steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reruns", nargs="+", required=True, help="reruns runs of one policy (scripts/rerun_failures.py)")
    ap.add_argument("--scorer", required=True, help="train_verifier run")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--margin", type=float, default=0.0, help="label only |A| > margin, the rest unknown")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, help="dry runs only: the first LIMIT failures")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    if args.limit and not args.debug:
        raise SystemExit("--limit is for dry runs (--debug) only")

    tables = []
    for r in args.reruns:
        t = pd.read_csv(Path(r) / "tables" / "reruns.csv")
        t["run"] = str(Path(r).resolve())
        tables.append(t)
    used = used_attempts(pd.concat(tables, ignore_index=True))
    if args.limit:
        used = used[used["index"].isin(sorted(used["index"].unique())[: args.limit])]
    jobs = [
        (
            Path(row.run) / "data" / "episodes" / f"{row.index:04d}_t{row.attempt}.pkl",
            row.index,
            row.attempt,
            bool(row.success),
        )
        for row in used.itertuples()
    ]
    cfg = load_config(yaml.safe_load((Path(args.reruns[0]) / "config.yaml").read_text())["config"])
    run = Run(
        cfg["task"]["name"],
        "label_segments",
        args.tag,
        {
            "reruns": [str(Path(r).resolve()) for r in args.reruns],
            "scorer": str(Path(args.scorer).resolve()),
            "good": f"A > {args.margin}",
            "bad": f"A < -{args.margin}" if args.margin > 0 else "A <= 0",
            "margin": args.margin,
            "episodes": "every attempt up to each failure's first success",
        },
        inputs=[str(Path(args.scorer) / "data" / "verifier.pt")],
        debug=args.debug,
    )
    scorer = V.Scorer.load(Path(args.scorer) / "data" / "verifier.pt")

    labelled, rows = [], []
    with mp.Pool(max(1, args.workers)) as pool:
        for path, index, attempt, success, length, cond, targets, steps in pool.imap(_read, jobs, chunksize=8):
            values = scorer.score(cond, targets, steps)
            adv = advantages(values, success)
            labelled.append(
                {
                    "episode": str(path),
                    "index": index,
                    "attempt": attempt,
                    "success": success,
                    "labels": step_labels(steps, adv, length, args.margin),
                }
            )
            rows += [
                {
                    "index": index,
                    "attempt": attempt,
                    "success": success,
                    "t": int(t),
                    "value": float(v),
                    "advantage": float(a),
                    "label": int(lab),
                }
                for t, v, a, lab in zip(steps, values, adv, segment_labels(adv, args.margin))
            ]
    with open(run.data / "labels.pkl", "wb") as f:
        pickle.dump(labelled, f)
    segments = pd.DataFrame(rows)
    run.save_table("segments", segments)
    good = segments.label == GOOD
    metrics = {
        "episodes": len(labelled),
        "successes": int(used.success.sum()),
        "env_steps": int(used.length.sum()),
        "segments": len(segments),
        "margin": args.margin,
        "shares": {
            name: round(float((segments.label == k).mean()), 4)
            for name, k in (("good", GOOD), ("bad", BAD), ("unknown", UNKNOWN))
        },
        "good_share_in_successes": round(float(good[segments.success].mean()), 4),
        "good_share_in_failures": round(float(good[~segments.success].mean()), 4),
        "good_segments_from_failures": round(float((~segments.success[good]).mean()), 4),
    }
    run.save_metrics(metrics)
    print(metrics)
    print(f"saved to {run.dir}")


if __name__ == "__main__":
    main()
