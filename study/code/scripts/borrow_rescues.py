"""Question 3: does a rescue transfer to another failure?

    python scripts/borrow_rescues.py --keys runs/transport/describe_rescues/<run> \
        --retest runs/transport/repeat_rescues/<run> [<more parts>] --tag r0_soe_s233
    ... --part 1/4                     # every fourth failure, starting with the first: four runs share the work

At every point of repeat_rescues.py: the most alike point of another failure by the fingerprint of
SOE's mu and sigma, that point's most reliable rescue (selfimprove/transfer.py), and its latent noise
applied here for one chunk, then the policy with a new seed stream ("borrowed"). Where the policy's
observation features find another rescue, that one is tried as well ("borrowed_cond"). To compare with:
"fresh" of repeat_rescues.py at the same points.

Writes tables/borrowed.csv (each point, the rescues it borrows and their distances),
tables/attempts.csv, and every successful attempt as point_of_no_return.py does.
"""

import argparse
import gzip
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import point_of_no_return as runner  # workers, saving successes
from selfimprove import frontier as F
from selfimprove import transfer as T
from selfimprove.branch import run_branch
from selfimprove.config import load_config
from selfimprove.rollout import Correction
from selfimprove.runs import Run

TRIES = 16


def _attempt(job):
    """One attempt: the borrowed eps for the first chunk, then the policy with a new seed stream."""
    key, model_xml, snapshot, horizon, ep_seed, t, arm, r, chunk, scale, eps, out_dir = job
    s = F.stream(ep_seed, t, r, arm)
    corr = Correction(kind="soe", steps=chunk, stream=s, scale=scale, eps=eps)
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
        runner._save_success(Path(out_dir) / f"t{t:03d}_{arm}_r{r}.pkl.gz", br.segment, chunk)
    return {
        **key,
        "t": t,
        "arm": arm,
        "r": r,
        "seed_stream": str(s),
        "success": br.success,
        "cost": br.cost,
        "seconds": round(time.time() - start, 2),
    }


def borrowed_rescues(points, keys, best, alpha):
    """For every point: the rescue borrowed under each fingerprint, with the distance to it."""
    idx = points["index"].to_numpy()
    mu, sigma, cond = keys["point_mu"], keys["point_sigma"], keys["point_cond"]
    d_ms = T.ms_distance(mu[:, None], sigma[:, None], mu[None], sigma[None], alpha)
    d_cond = np.linalg.norm(cond[:, None] - cond[None], axis=-1)
    out = points[T.POINT + ["position"]].copy()
    for name, d in (("ms", d_ms), ("cond", d_cond)):
        j, dist = T.nearest_other(idx, d)
        src = points.iloc[j][T.POINT].reset_index(drop=True).rename(columns={c: f"{name}_from_{c}" for c in T.POINT})
        out = pd.concat([out, src], axis=1)
        out[f"{name}_distance"] = dist
        chosen = best.rename(
            columns={
                **{c: f"{name}_from_{c}" for c in T.POINT},
                "stored_k": f"{name}_stored_k",
                "reuse_successes": f"{name}_reuse_successes",
            }
        )
        out = out.merge(chosen, on=[f"{name}_from_{c}" for c in T.POINT], how="left")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", required=True, help="run of describe_rescues.py")
    ap.add_argument("--retest", nargs="+", required=True, help="runs of repeat_rescues.py, one per part")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--part", default="1/1", help="i/n: every n-th failure, starting with the i-th")
    ap.add_argument("--workers", type=int, default=runner.workers.default_count())
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--limit", type=int, help="dry runs only: at most this many test points")
    ap.add_argument("--tries", type=int, help="dry runs only: tries per arm")
    args = ap.parse_args()
    if (args.limit or args.tries) and not args.debug:
        raise SystemExit("--limit and --tries are for dry runs (--debug) only")
    tries = args.tries or TRIES

    keys_dir = Path(args.keys)
    kc = yaml.safe_load((keys_dir / "config.yaml").read_text())
    rc = yaml.safe_load((Path(args.retest[0]) / "config.yaml").read_text())
    if sorted(kc["retest"]) != sorted(args.retest):
        raise SystemExit("the fingerprints were computed for other runs of repeat_rescues.py")
    keys = dict(np.load(keys_dir / "data" / "keys.npz"))
    points = pd.read_csv(keys_dir / "tables" / "points.csv")
    retest = pd.concat([pd.read_csv(Path(r) / "tables" / "attempts.csv") for r in args.retest], ignore_index=True)
    best = T.most_reliable(retest)
    alpha = rc["soe_scale"]
    plan = borrowed_rescues(points, keys, best, alpha)

    failures = plan[["split", "index"]].drop_duplicates().sort_values("index").reset_index(drop=True)
    i, n = (int(x) for x in args.part.split("/"))
    plan = plan.merge(failures.iloc[i - 1 :: n], on=["split", "index"])
    if args.limit:
        plan = plan.head(args.limit)

    cfg = load_config(rc["config"])
    rollouts = Path(rc["rollouts_run"])
    run = Run(
        cfg["task"]["name"],
        "borrow_rescues",
        args.tag,
        {
            "keys": str(keys_dir),
            "retest": args.retest,
            "part": args.part,
            "tries": tries,
            "points": int(len(plan)),
            "workers": args.workers,
            **{k: rc[k] for k in ("config", "rollouts_run", "checkpoint", "horizon", "chunk", "soe_scale")},
        },
        inputs=[rc["checkpoint"]],
        debug=args.debug,
    )
    run.save_table("borrowed", plan)

    frontier_runs = [Path(r) for r in rc["runs"]]

    def stored_eps(split, index, t, k):
        path = [
            p
            for r in frontier_runs
            for p in (r / "data" / "successes" / f"{split}_{index:04d}").glob(f"t{int(t):03d}_soe_one_k{int(k)}.pkl.gz")
        ]
        if len(path) != 1:
            raise SystemExit(f"stored chunk not found: {split} {index} t{t} k{k}")
        with gzip.open(path[0]) as f:
            return pickle.load(f)["eps"][0]

    jobs, chunk = [], rc["chunk"]
    for (split, index), part in plan.groupby(["split", "index"]):
        with open(rollouts / "data" / "episodes" / split / f"{index:04d}.pkl", "rb") as f:
            ep = pickle.load(f)["episode"]
        out_dir = run.data / "successes" / f"{split}_{index:04d}"
        out_dir.mkdir(parents=True)
        key = {"split": split, "split_id": int(ep.seed[0]), "index": int(index)}
        for p in part.itertuples():
            snap = ep.segment.snapshot(int(p.t))
            point = {**key, "position": p.position}
            arms = [("borrowed", "ms")]
            same = (p.cond_from_index, p.cond_from_t, p.cond_stored_k) == (p.ms_from_index, p.ms_from_t, p.ms_stored_k)
            if not same:
                arms.append(("borrowed_cond", "cond"))
            for arm, name in arms:
                eps = stored_eps(
                    getattr(p, f"{name}_from_split"),
                    getattr(p, f"{name}_from_index"),
                    getattr(p, f"{name}_from_t"),
                    getattr(p, f"{name}_stored_k"),
                )
                jobs += [
                    (
                        point,
                        ep.model_xml,
                        snap,
                        rc["horizon"],
                        tuple(ep.seed),
                        int(p.t),
                        arm,
                        r,
                        chunk,
                        alpha,
                        eps,
                        str(out_dir),
                    )
                    for r in range(tries)
                ]
    print(f"{len(plan)} test points of {plan['index'].nunique()} failures; {len(jobs)} attempts", flush=True)

    start = time.time()
    attempts = T.table_of(runner._run(cfg, rc["checkpoint"], args.workers, _attempt, jobs))
    run.save_table("attempts", attempts)
    run.save_metrics(
        {
            "wall_seconds": time.time() - start,
            "attempts": int(len(attempts)),
            "rate": {arm: float(g.success.mean()) for arm, g in attempts.groupby("arm")},
        }
    )
    print({arm: float(g.success.mean()) for arm, g in attempts.groupby("arm")})
    print(f"saved to {run.dir}")


if __name__ == "__main__":
    main()
