"""Question 1, a check: the policy's own success rate at the perturbed points, measured again.

    python scripts/recheck_points.py --runs runs/square/point_of_no_return/<run> [<more parts>] --tag r0_soe_s233

Question 1 compares each perturbation with the "reseed" rate at the same point, and that rate comes
from the attempts that also decided whether the point is below tau. The points after the frontier are
those whose attempts happened to come out low, so their reseed rate is biased low there (and high
before the frontier). This runs ``perturb_trials`` new reseed attempts at every perturbed point with
t > 0, from their own seed stream (arm ``reseed_fresh``), and computes the gains and the rates by
position with these in place of the first ones.

Writes tables/attempts.csv (the new attempts), metrics.json (the gains and the rates by position, with
the fresh and with the first attempts), and the successful attempts as point_of_no_return.py does.
"""

import argparse
import pickle
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import point_of_no_return as runner  # its worker functions
from selfimprove import frontier as F
from selfimprove.config import load_config
from selfimprove.runs import Run

ARM = "reseed_fresh"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="runs of point_of_no_return.py, one per part")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workers", type=int, default=runner.workers.default_count())
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--limit", type=int, help="dry runs only: at most this many points")
    args = ap.parse_args()
    if args.limit and not args.debug:
        raise SystemExit("--limit is for dry runs (--debug) only")

    runs = [Path(r) for r in args.runs]
    configs = [yaml.safe_load((r / "config.yaml").read_text()) for r in runs]
    for c in configs[1:]:
        differ = [k for k in runner.SAME if c[k] != configs[0][k]]
        if differ:
            raise SystemExit(f"the runs differ in {differ}")
    fc = configs[0]
    tables = {
        name: pd.concat([pd.read_csv(r / "tables" / f"{name}.csv") for r in runs], ignore_index=True)
        for name in ("attempts", "points", "failures")
    }
    later = tables["points"][tables["points"].t > 0].sort_values(["index", "t"]).reset_index(drop=True)
    if args.limit:
        later = later.head(args.limit)

    cfg = load_config(fc["config"])
    rollouts = Path(fc["rollouts_run"])
    run = Run(
        cfg["task"]["name"],
        "recheck_points",
        args.tag,
        {
            "runs": [str(r) for r in runs],
            "points": int(len(later)),
            "trials": fc["perturb_trials"],
            "workers": args.workers,
            **{k: fc[k] for k in ("config", "rollouts_run", "checkpoint", "horizon", "chunk")},
        },
        inputs=[fc["checkpoint"]],
        debug=args.debug,
    )

    jobs = []
    for split, index in later[["split", "index"]].drop_duplicates().itertuples(index=False):
        with open(rollouts / "data" / "episodes" / split / f"{index:04d}.pkl", "rb") as f:
            ep = pickle.load(f)["episode"]
        out_dir = run.data / "successes" / f"{split}_{index:04d}"
        out_dir.mkdir(parents=True)
        key = {"split": split, "split_id": int(ep.seed[0]), "index": int(index)}
        for t in later[(later.split == split) & (later["index"] == index)].t:
            snap = ep.segment.snapshot(int(t))
            jobs += [
                (
                    key,
                    ep.model_xml,
                    snap,
                    fc["horizon"],
                    tuple(ep.seed),
                    int(t),
                    k,
                    ARM,
                    fc["chunk"],
                    None,
                    str(out_dir),
                )
                for k in range(fc["perturb_trials"])
            ]
    start = time.time()
    fresh = pd.DataFrame([row for row, _ in runner._run(cfg, fc["checkpoint"], args.workers, runner._single, jobs)])
    fresh = fresh.sort_values(["index", "t", "k"]).reset_index(drop=True)
    run.save_table("attempts", fresh)

    # the first reseed attempts at the perturbed points t > 0, replaced by the fresh ones
    key = ["split", "index", "t"]
    old = tables["attempts"]
    at_points = old.merge(later[key], on=key, how="left", indicator=True)["_merge"].eq("both").to_numpy()
    attempts = pd.concat(
        [old[~(at_points & (old.arm == "reseed").to_numpy())], fresh.assign(arm="reseed")], ignore_index=True
    )
    points = tables["points"].merge(later[key], on=key) if args.limit else tables["points"]
    summary = F.summarize(attempts, points, tables["failures"], fc["gate_rescued"])
    original = F.summarize(old, points, tables["failures"], fc["gate_rescued"])
    metrics = {"points": int(len(later)), "attempts": int(len(fresh)), "wall_seconds": time.time() - start}
    for arm in ("soe_one", "soe_all"):
        metrics[f"gain_{arm}"] = {
            "fresh_reseed": summary.get(f"gain_{arm}"),
            "first_reseed": original.get(f"gain_{arm}"),
        }
    metrics["by_position_reseed"] = {
        pos: {
            "fresh": summary["by_position"].get(f"{pos}/reseed"),
            "first": original["by_position"].get(f"{pos}/reseed"),
        }
        for pos in ("avoid", "recover", "no_frontier")
    }
    run.save_metrics(metrics)
    for arm in ("soe_one", "soe_all"):
        print(arm, {k: (v or {}).get("mean_difference") for k, v in metrics[f"gain_{arm}"].items()})
    print(f"saved to {run.dir}")


if __name__ == "__main__":
    main()
