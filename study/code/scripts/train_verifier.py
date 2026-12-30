"""Train the scorer on the policy's own episodes: which chunks lead to success?

    python scripts/train_verifier.py --runs <rollouts runs on the verifier split> --tag scorer_pi0
    python scripts/train_verifier.py --runs <normal runs> <coin run> --tag scorer_coin

UF-OPS's classifier with the settings of the config's ``scorer`` section (selfimprove/verifier.py). Every
chunk the policy predicted in the episodes (scripts/rollout.py on the ``verifier`` split) is a sample,
labelled with its episode's outcome. A scorer that has to judge explored chunks as well needs to have
seen some: it also gets episodes made with ``--coin``. All episodes of one initial state stay on the
same side of the 80/20 validation split. The runs must come from one policy with one execution horizon.

``--states N`` keeps the episodes of the first N initial states (how many episodes does the scorer
need?); ``--limit`` does the same in a dry run.

Writes data/verifier.pt (verifier.Scorer), tables/samples.csv (counts per run) and metrics.json
(validation loss per epoch and the best epoch; validation AUC over all runs, and for the normal and the
coin episodes apart).
"""

import argparse
import multiprocessing as mp
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfimprove import verifier as V
from selfimprove.config import load_config
from selfimprove.runs import Run


def _episode_samples(job):
    path, index, r = job
    with open(path, "rb") as f:
        seg = pickle.load(f)["episode"].segment
        # each file is read once: drop it from the page cache, which can count as this program's memory
        # (the 12,000 episodes of the Transport policy are 50 GB of files)
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    cond, targets, steps, y = V.segment_samples(seg)
    return cond, targets, steps, y, np.full(len(y), index), np.full(len(y), r)


def load_samples(run_dirs, limit=None, workers=8):
    """All samples of the episodes of ``run_dirs``, with the initial state (group) and run of each.

    Episodes are read in parallel processes (one takes about 2 s) and copied into arrays of the final
    size as they arrive, so that the parent holds only the episodes in flight besides the arrays.
    Collecting all of them first and joining them afterwards takes twice the memory, and the samples of
    12,000 `Transport` episodes (a state of 4132 numbers each) take about 16.5 GB. The arrays are sized by
    the episodes' lengths, one chunk every ``execute`` steps; rows that stay empty are cut off."""
    jobs, capacity = [], 0
    for r, run_dir in enumerate(run_dirs):
        run_cfg = yaml.safe_load((Path(run_dir) / "config.yaml").read_text())
        execute = run_cfg.get("execute") or load_config(run_cfg["config"])["policy"]["execute"]
        table = pd.read_csv(Path(run_dir) / "tables" / "episodes.csv")
        if limit:
            table = table[table["index"] < limit]
        for row in table.itertuples():
            name = f"{row.index:04d}.pkl" if row.repeat == 0 else f"{row.index:04d}_r{row.repeat}.pkl"
            jobs.append((Path(run_dir) / "data" / "episodes" / row.split / name, row.index, r))
            capacity += -(-row.length // execute)
    fields, n = None, 0
    workers = max(1, min(workers, len(os.sched_getaffinity(0))))
    window = 64 * workers  # episodes handed out at a time: the readers run ahead by at most this many
    with mp.Pool(workers) as pool:
        for w in range(0, len(jobs), window):
            for part in pool.imap(_episode_samples, jobs[w : w + window], chunksize=16):
                if fields is None:
                    fields = [np.empty((capacity, *x.shape[1:]), dtype=x.dtype) for x in part]
                k = len(part[0])
                if n + k > capacity:
                    raise RuntimeError("an episode has more chunks than its length allows: check execute")
                for out, x in zip(fields, part):
                    out[n : n + k] = x
                n += k
    return [f[:n] for f in fields]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="rollouts runs of the policy on the verifier split")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--epochs", type=int, help="dry runs only: fewer epochs than the config's")
    ap.add_argument("--limit", type=int, help="dry runs only: initial states below this index")
    ap.add_argument("--states", type=int, help="only the episodes of the initial states below this index")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    if (args.limit or args.epochs) and not args.debug:
        raise SystemExit("--limit and --epochs are for dry runs (--debug) only")
    if args.limit and args.states:
        raise SystemExit("--limit or --states, not both")

    configs = [yaml.safe_load((Path(r) / "config.yaml").read_text()) for r in args.runs]
    if len({c["checkpoint"] for c in configs}) != 1:
        raise SystemExit("the runs must come from one policy (UF-OPS: other policies' data does not help)")
    if len({c.get("execute") for c in configs}) != 1:
        raise SystemExit("the runs must play the same number of actions per chunk")
    if any(c["explore"] for c in configs):
        raise SystemExit(
            "where every chunk explores, an outcome also reflects the exploring that follows: use --coin episodes"
        )
    cfg = load_config(configs[0]["config"])
    run = Run(
        cfg["task"]["name"],
        "train_verifier",
        args.tag,
        {
            "runs": args.runs,
            "coin": [c.get("coin") for c in configs],
            "execute": configs[0].get("execute"),
            "checkpoint": configs[0]["checkpoint"],
            "scorer": cfg["scorer"],
            "epochs": args.epochs,
            "limit": args.limit,
            "states": args.states,
        },
        inputs=[configs[0]["checkpoint"]],
        debug=args.debug,
    )

    cond, targets, steps, y, groups, source = load_samples(args.runs, args.limit or args.states)
    scorer, hist = V.train(cond, targets, steps, y, groups, cfg["scorer"], epochs=args.epochs)
    scorer.save(run.data / "verifier.pt")

    val = V.split_groups(groups, cfg["scorer"]["val_fraction"])
    # scored in parts: the validation states alone can take 3 GB, and standardizing copies them twice
    p = np.concatenate(
        [
            scorer.score(cond[i], targets[i], steps[i])
            for i in np.array_split(np.flatnonzero(val), max(1, int(val.sum()) // 50000))
        ]
    )
    per_run = {}
    for kind in ("normal", "coin"):
        runs = [r for r, c in enumerate(configs) if bool(c.get("coin")) == (kind == "coin")]
        m = np.isin(source[val], runs)
        if len(np.unique(y[val][m])) == 2:
            per_run[kind] = float(roc_auc_score(y[val][m], p[m]))
    counts = pd.DataFrame(
        {
            "run": [str(r) for r in args.runs],
            "kind": ["coin" if c.get("coin") else "normal" for c in configs],
            "samples": [int((source == r).sum()) for r in range(len(args.runs))],
            "success_share": [float(y[source == r].mean()) for r in range(len(args.runs))],
        }
    )
    run.save_table("samples", counts)
    run.save_metrics(
        {
            "training": hist,
            "best_val_loss": hist["best_val_loss"],
            "val_auc": float(roc_auc_score(y[val], p)) if len(np.unique(y[val])) == 2 else None,
            "val_auc_per_run": per_run,
            "samples": int(len(y)),
            "initial_states": int(len(np.unique(groups))),
        }
    )
    print(counts.to_string(index=False))
    print("best epoch", hist["best_epoch"], "validation loss", round(hist["best_val_loss"], 4))
    print(f"saved to {run.dir}")


if __name__ == "__main__":
    main()
