"""Question 2: is a rescue a skill, or was it luck?

    python scripts/repeat_rescues.py --runs runs/square/point_of_no_return/<run> [<more parts>] --tag r0_soe_s233
    ... --part 1/4                     # every fourth failure, starting with the first: four runs share the work

At every point (failure, t > 0) where perturbing one chunk rescued the failure (point_of_no_return.py,
"soe_one"), the first two such successes by attempt number are the stored chunks (selfimprove/retest.py).
From the exact saved state, each stored chunk is used again: "replay" executes its recorded actions,
"same_eps" generates the chunk again from its recorded latent noise; then the policy takes over with a
new seed stream. For comparison, "fresh" draws a new latent noise at the same point, as
point_of_no_return.py did. Every attempt runs to success or the episode limit and is counted in
environment steps.

Writes tables/stored.csv (the stored chunks of this part), tables/attempts.csv, metrics.json
(retest.summarize), and every successful attempt as point_of_no_return.py does (data/successes/).
"""

import argparse
import gzip
import pickle
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import point_of_no_return as runner  # workers, saving successes
from selfimprove import frontier as F
from selfimprove import retest as R
from selfimprove.branch import run_branch
from selfimprove.config import load_config
from selfimprove.rollout import Correction
from selfimprove.runs import Run

PER_POINT = 2  # stored chunks per point
TRIES = 8  # tries of each stored chunk, per arm
FRESH = 16  # tries of a newly drawn perturbation, per point
STREAM = {"replay": "replay", "same_eps": "same_eps", "fresh": "soe_one_fresh"}


def _retest(job):
    """One attempt: the first chunk by ``arm``, then the policy with a new seed stream."""
    key, model_xml, snapshot, horizon, ep_seed, t, arm, stored_k, r, chunk, scale, stored, out_dir = job
    k = r if arm == "fresh" else 100 * stored_k + r
    s = F.stream(ep_seed, t, k, STREAM[arm])
    if arm == "replay":
        corr = Correction(kind="replay", steps=len(stored["actions"]), actions=stored["actions"])
    else:
        corr = Correction(
            kind="soe", steps=chunk, stream=s, scale=scale, eps=stored["eps"] if arm == "same_eps" else None
        )
    start = time.time()
    br = run_branch(
        runner.workers.env(),
        runner.workers.policy(),
        model_xml,
        snapshot,
        horizon,
        stream=s,
        correction=corr,
        episode_seed=ep_seed,
    )
    if br.success:
        name = f"t{t:03d}_{arm}" + ("" if arm == "fresh" else f"_s{stored_k}") + f"_r{r}.pkl.gz"
        runner._save_success(Path(out_dir) / name, br.segment, chunk)
    return {
        **key,
        "t": t,
        "arm": arm,
        "stored_k": stored_k,
        "r": r,
        "seed_stream": str(s),
        "success": br.success,
        "cost": br.cost,
        "seconds": round(time.time() - start, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="runs of point_of_no_return.py, one per part")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--part", default="1/1", help="i/n: every n-th failure with stored chunks, starting with the i-th")
    ap.add_argument("--workers", type=int, default=runner.workers.default_count())
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--limit", type=int, help="dry runs only: at most this many points")
    ap.add_argument("--tries", type=int, nargs=2, metavar=("STORED", "FRESH"), help="dry runs only: tries per arm")
    args = ap.parse_args()
    if (args.limit or args.tries) and not args.debug:
        raise SystemExit("--limit and --tries are for dry runs (--debug) only")
    tries, fresh = args.tries or (TRIES, FRESH)

    runs = [Path(r) for r in args.runs]
    configs = [yaml.safe_load((r / "config.yaml").read_text()) for r in runs]
    for c in configs[1:]:
        differ = [k for k in runner.SAME if c[k] != configs[0][k]]
        if differ:
            raise SystemExit(f"the runs differ in {differ}")
    fc = configs[0]
    tables = {
        name: pd.concat([pd.read_csv(r / "tables" / f"{name}.csv").assign(run=str(r)) for r in runs], ignore_index=True)
        for name in ("attempts", "points")
    }
    stored = R.stored_chunks(tables["attempts"], tables["points"], PER_POINT)
    failures = stored[["split", "index"]].drop_duplicates().sort_values("index").reset_index(drop=True)
    i, n = (int(x) for x in args.part.split("/"))
    stored = stored.merge(failures.iloc[i - 1 :: n], on=["split", "index"])
    if args.limit:
        points = stored[["split", "index", "t"]].drop_duplicates().head(args.limit)
        stored = stored.merge(points, on=["split", "index", "t"])
    n_points = int(len(stored[["split", "index", "t"]].drop_duplicates()))
    stored["recorded_steps"] = 0  # filled below: length of the stored success from step t
    run_of = tables["attempts"].drop_duplicates(["split", "index"]).set_index(["split", "index"]).run

    cfg = load_config(fc["config"])
    rollouts = Path(fc["rollouts_run"])
    run = Run(
        cfg["task"]["name"],
        "repeat_rescues",
        args.tag,
        {
            "runs": [str(r) for r in runs],
            "part": args.part,
            "per_point": PER_POINT,
            "tries": tries,
            "fresh": fresh,
            "stored_chunks": int(len(stored)),
            "points": n_points,
            "workers": args.workers,
            "soe_scale": fc["soe_scale"],
            **{k: fc[k] for k in ("config", "rollouts_run", "checkpoint", "horizon", "chunk")},
        },
        inputs=[fc["checkpoint"]],
        debug=args.debug,
    )
    jobs, chunk = [], fc["chunk"]
    for (split, index), part in stored.groupby(["split", "index"]):
        with open(rollouts / "data" / "episodes" / split / f"{index:04d}.pkl", "rb") as f:
            ep = pickle.load(f)["episode"]
        out_dir = run.data / "successes" / f"{split}_{index:04d}"
        out_dir.mkdir(parents=True)
        key = {"split": split, "split_id": int(ep.seed[0]), "index": int(index)}
        for t, at_t in part.groupby("t"):
            snap = ep.segment.snapshot(int(t))
            common = (ep.model_xml, snap, fc["horizon"], tuple(ep.seed), int(t))
            point = {**key, "position": at_t.position.iloc[0]}
            for k in at_t.k:
                path = (
                    Path(run_of[(split, index)])
                    / "data"
                    / "successes"
                    / f"{split}_{index:04d}"
                    / f"t{int(t):03d}_soe_one_k{k}.pkl.gz"
                )
                with gzip.open(path) as f:
                    rec = pickle.load(f)
                if rec["start_step"] != t or rec["eps"][0] is None:
                    raise SystemExit(f"unexpected stored chunk {path}")
                chunk_data = {"actions": rec["actions"][:chunk], "eps": rec["eps"][0]}
                stored.loc[(stored["index"] == index) & (stored.t == t) & (stored.k == k), "recorded_steps"] = len(
                    rec["actions"]
                )
                for arm in ("replay", "same_eps"):
                    jobs += [
                        (point, *common, arm, int(k), r, chunk, fc["soe_scale"], chunk_data, str(out_dir))
                        for r in range(tries)
                    ]
            jobs += [
                (point, *common, "fresh", None, r, chunk, fc["soe_scale"], None, str(out_dir)) for r in range(fresh)
            ]
    run.save_table("stored", stored)
    print(
        f"{len(stored)} stored chunks at {n_points} points of {stored['index'].nunique()} failures; "
        f"{len(jobs)} attempts",
        flush=True,
    )

    start = time.time()
    rows = runner._run(cfg, fc["checkpoint"], args.workers, _retest, jobs)
    attempts = R.table_of(rows)
    run.save_table("attempts", attempts)
    metrics = {"wall_seconds": time.time() - start, **R.summarize(attempts)}
    run.save_metrics(metrics)
    print({arm: v["rate"] for arm, v in metrics["by_arm"].items()})
    print(f"saved to {run.dir}")


if __name__ == "__main__":
    main()
