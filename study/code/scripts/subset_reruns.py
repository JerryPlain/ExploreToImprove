"""A subset of the successful retries of one or more runs, as a run that scripts/train_policy.py
``--reruns`` takes.

    python scripts/subset_reruns.py --run <reruns runs> --first --tag round1
    python scripts/subset_reruns.py --run <rendered_reruns run> --count 328 --seed 0 --tag teacher_328

``--first``: every failure is tried in the order of its attempts, over all the runs given (e.g. the
attempts k = 0-9 and 10-19), and the trying stops at its first success; that success is kept, later
attempts are neither used nor counted. ``env_steps`` in the metrics is what this costs: every attempt up
to and including the first success, and all attempts of the failures never rescued.

``--count``: so many successes, drawn at random with a fixed seed. The study trained one policy on 379
rescues of policy and scorer and one on 328 of the policy alone; to tell whether the first are better or
only more, a third one learned from 328 of the 379.

The episode files are hard links to the source runs' (for image runs, the same rendered images), and
tables/reruns.csv lists the chosen ones. Simulates and renders nothing.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfimprove.config import load_config
from selfimprove.runs import Run


def used_attempts(table):
    """The attempts tried when every failure stops at its first success: all attempts up to and
    including it, and all attempts of a failure never rescued."""
    table = table.sort_values(["index", "attempt"]).reset_index(drop=True)
    limit = table["index"].map(table[table.success].groupby("index").attempt.min())
    return table[limit.isna() | (table.attempt <= limit)].reset_index(drop=True)


def first_successes(table):
    """Per failure, its first successful attempt; and the steps of every attempt up to it (all attempts
    of a failure never rescued)."""
    used = used_attempts(table)
    return used[used.success].reset_index(drop=True), int(used.length.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--run",
        nargs="+",
        required=True,
        help="runs with tables/reruns.csv and data/episodes (e.g. reruns, rendered_reruns)",
    )
    how = ap.add_mutually_exclusive_group(required=True)
    how.add_argument("--count", type=int, help="this many successful reruns, drawn at random")
    how.add_argument("--first", action="store_true", help="the first successful attempt of every failure")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    sources = [Path(r).resolve() for r in args.run]
    table = pd.concat(
        [pd.read_csv(src / "tables" / "reruns.csv").assign(source=str(src)) for src in sources], ignore_index=True
    )
    if table.duplicated(["index", "attempt"]).any():
        raise SystemExit("the runs share attempts of the same failure")
    configs = {yaml.safe_load((src / "config.yaml").read_text())["config"] for src in sources}
    if len(configs) != 1:
        raise SystemExit(f"the runs have different configs: {sorted(configs)}")
    config = configs.pop()
    successes = table[table.success].reset_index(drop=True)
    env_steps = None
    if args.first:
        chosen, env_steps = first_successes(table)
    else:
        if args.count > len(successes):
            raise SystemExit(f"the runs have only {len(successes)} successful reruns")
        pick = np.sort(np.random.default_rng(args.seed).choice(len(successes), args.count, replace=False))
        chosen = successes.iloc[pick].reset_index(drop=True)
    run = Run(
        load_config(config)["task"]["name"],
        "rerun_subset",
        args.tag,
        {
            "config": config,
            "sources": [str(s) for s in sources],
            "count": args.count,
            "first": args.first,
            "seed": args.seed,
            "of": len(successes),
        },
        inputs=[str(src / "tables" / "reruns.csv") for src in sources],
        debug=args.debug,
    )
    (run.data / "episodes").mkdir()
    for row in chosen.itertuples():
        name = f"{row.index:04d}_t{row.attempt:d}.pkl"
        os.link(Path(row.source) / "data" / "episodes" / name, run.data / "episodes" / name)
    run.save_table("reruns", chosen)
    metrics = {
        "episodes": len(chosen),
        "of": len(successes),
        "steps": int(chosen.length.sum()),
        "source_steps": int(successes.length.sum()),
        "failures": int(table["index"].nunique()),
        "attempts": len(table),
    }
    if env_steps is not None:
        metrics["env_steps"] = env_steps
    run.save_metrics(metrics)
    print(f"{len(chosen)} of {len(successes)} successful reruns, {int(chosen.length.sum())} steps; saved to {run.dir}")


if __name__ == "__main__":
    main()
