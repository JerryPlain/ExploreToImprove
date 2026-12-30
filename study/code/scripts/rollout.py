"""Run a policy on fixed initial states and save every episode.

    python scripts/rollout.py --config square_lowdim --checkpoint <ckpt> --splits <splits run> --split pool \
        --tag pi0_s233
    python scripts/rollout.py --config square_lowdim --checkpoint <ckpt> --splits <splits run> --split eval \
        --repeats 5 --experiment eval --tag pi0_s233
    python scripts/rollout.py ... --split debug --explore soe --tag try --debug

``pool`` holds the practice scenes, ``eval`` the test scenes, ``verifier`` the scorer's; the runs go to
runs/<task>/rollouts/, or eval/ with ``--experiment eval``. ``--explore soe`` or ``sime`` explores for the
whole episode (noise scale from the config's ``explore`` section, or ``--scale``); practice and test
episodes do not explore, only the retries do (scripts/rerun_failures.py). ``--coin`` makes every chunk
the policy's own or SOE's with equal chance (verifier.CoinFlip: training episodes for a scorer that also
sees explored chunks). ``--select plain10 --scorer <train_verifier run>`` chooses every chunk among 10 of
the policy's own candidates by the scorer (verifier.Selector: UF-OPS's best of N; also ``mixed``,
``soe10``, and ``mixed_random`` without a scorer). ``--execute N`` plays N actions of each predicted
chunk (default: the whole chunk, or what the policy was trained for).

Episode ``index`` of split ``split_id`` uses the policy seed stream ``(split_id, index)``; with
``--repeats R``, repeat r > 0 uses ``(split_id, index, r)`` and is saved as ``<index>_r<r>.pkl``;
``--first-repeat F`` runs repeats F ... F + R - 1 instead, other seeds for the same states (to sort the
scenes by one set of repeats and to compare policies on another). Episodes run ``--workers`` at a time,
their environments in worker processes stepping together and the policy predicting all their chunks of a
step in one batch (selfimprove/vec_rollout.py); every episode is saved to
``<data>/episodes/<split>/<index>.pkl`` in full except its camera images: nothing reads them, and the
simulator states are enough to restore any step (and to render its images again). tables/episodes.csv
has one row per episode: success, length and time.
"""

import argparse
import pickle
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfimprove import policy as P
from selfimprove import splits, task, vec_rollout, verifier
from selfimprove.config import load_config
from selfimprove.runs import RUNS_ROOT, Run, find_run
from selfimprove.stats import wilson


def episode_seed(split_id, index, r):
    """Seed stream and file name of repeat ``r`` of the episode at initial state ``index``."""
    if r == 0:  # repeat 0: the usual episode
        return (split_id, index), f"{index:04d}.pkl"
    return (split_id, index, r), f"{index:04d}_r{r}.pkl"


def summarize(table):
    metrics = {}
    for name, part in table.groupby("split", sort=False):
        k, n = int(part.success.sum()), len(part)
        metrics[name] = {
            "episodes": n,
            "successes": k,
            "success_rate": k / n,
            "success_rate_ci95": wilson(k, n),
            "failures": n - k,
            "mean_length_success": float(part[part.success].length.mean()) if k else None,
            "seconds_per_episode": float(part.seconds.mean()),
        }
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True, help="policy saved by scripts/train_policy.py")
    ap.add_argument("--splits", required=True, help="directory of a `splits` run")
    ap.add_argument("--split", nargs="+", required=True)
    ap.add_argument("--count", type=int, help="only COUNT initial states of each split (from --start)")
    ap.add_argument("--start", type=int, default=0, help="first initial state, to run a split in parts")
    ap.add_argument("--repeats", type=int, default=1, help="episodes per initial state, each with its own seed")
    ap.add_argument("--first-repeat", type=int, default=0, help="first repeat (other seeds for the same states)")
    ap.add_argument("--workers", type=int, default=vec_rollout.default_count(), help="episodes run together")
    ap.add_argument("--explore", choices=("soe", "sime"), help="explore for the whole episode")
    ap.add_argument("--scale", type=float, help="noise scale (default: the config's)")
    ap.add_argument("--coin", action="store_true", help="each chunk the policy's own or SOE's, equal chance")
    ap.add_argument("--select", choices=tuple(verifier.MODES), help="choose every chunk among candidates")
    ap.add_argument("--scorer", help="a scorer's file, its train_verifier run, or the run's tag (see --select)")
    ap.add_argument("--execute", type=int, help="actions played per predicted chunk (default: the whole chunk)")
    ap.add_argument("--experiment", choices=("rollouts", "eval"), default="rollouts")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    checkpoint = Path(args.checkpoint).resolve()
    scale = None
    if sum(map(bool, (args.explore, args.coin, args.select))) > 1:
        raise SystemExit("--explore, --coin and --select exclude each other")
    if bool(args.scorer) != (args.select not in (None, "mixed_random")):
        raise SystemExit("--scorer goes with --select plain10, mixed or soe10, and only with those")
    scorer = None
    if args.scorer:
        scorer = Path(args.scorer)
        if not scorer.is_file():  # but a run, or the tag of one
            scorer_runs = RUNS_ROOT / cfg["task"]["name"] / "train_verifier"
            scorer_run = scorer if scorer.is_dir() else find_run(scorer_runs, args.scorer)
            scorer = scorer_run / "data" / "verifier.pt"
        scorer = scorer.resolve()
    select_scale = cfg["explore"]["soe_scale"] if args.select else None
    if args.explore:
        scale = args.scale if args.scale is not None else cfg["explore"][f"{args.explore}_scale"]
    coin = (args.scale if args.scale is not None else cfg["explore"]["soe_scale"]) if args.coin else None
    split_files = [Path(args.splits) / "data" / f"{name}.pkl" for name in args.split]
    run_cfg = {
        "config": args.config,
        "splits_run": str(args.splits),
        "split": args.split,
        "count": args.count,
        "start": args.start,
        "repeats": args.repeats,
        "first_repeat": args.first_repeat,
        "device": cfg["device"],
        "horizon": cfg["task"]["horizon"],
        "workers": args.workers,
        "checkpoint": str(checkpoint),
        "explore": args.explore,
        "scale": scale,
        "coin": coin,
        "select": args.select,
        "scorer": str(scorer) if scorer else None,
        "select_scale": select_scale,
        "execute": args.execute,
    }
    run = Run(
        cfg["task"]["name"],
        args.experiment,
        args.tag,
        run_cfg,
        debug=args.debug,
        inputs=[checkpoint, *split_files] + ([scorer] if scorer else []),
    )
    selector = verifier.CoinFlip(coin) if coin else None
    if args.select:  # the scorer's checkpoint stores its settings
        selector = verifier.Selector(verifier.Scorer.load(scorer) if scorer else None, args.select, select_scale)

    jobs = []
    for name, path in zip(args.split, split_files):
        states = splits.load(path)
        split_id = cfg["splits"][name][0]
        (run.data / "episodes" / name).mkdir(parents=True, exist_ok=True)
        chosen = sorted(states)[args.start :]
        for index in chosen[: args.count]:
            for r in range(args.first_repeat, args.first_repeat + args.repeats):
                seed, file = episode_seed(split_id, index, r)
                jobs.append(
                    vec_rollout.Job(
                        key=(name, split_id, index, r, run.data / "episodes" / name / file),
                        init=states[index],
                        seed=seed,
                        horizon=cfg["task"]["horizon"],
                        explore=args.explore,
                        scale=scale,
                        selector=selector,
                    )
                )

    start = time.time()
    rows = []
    device = torch.device(cfg["device"])
    P.make_deterministic()
    model, policy_cfg = P.load_model(checkpoint, device)
    with vec_rollout.EnvPool(min(args.workers, len(jobs)), vec_rollout.TaskEnv, cfg) as pool:
        candidates = len(verifier.MODES[args.select]) if args.select and args.select != "mixed_random" else 1
        for (name, split_id, index, r, out), ep, seconds in vec_rollout.run_episodes(
            pool, model, policy_cfg, device, jobs, candidates=candidates, execute=args.execute
        ):
            ep.segment.obs = [task.without_images(o) for o in ep.segment.obs]
            with open(out, "wb") as f:
                pickle.dump({"episode": ep}, f)
            rows.append(
                {
                    "split": name,
                    "split_id": split_id,
                    "index": index,
                    "repeat": r,
                    "success": ep.success,
                    "length": ep.segment.cost,
                    "seconds": round(seconds, 2),
                }
            )
            if len(rows) % 20 == 0 or len(rows) == len(jobs):
                print(f"[{len(rows)}/{len(jobs)}] {sum(r['success'] for r in rows)} successful", flush=True)

    table = pd.DataFrame(rows).sort_values(["split_id", "index", "repeat"]).reset_index(drop=True)
    run.save_table("episodes", table)
    metrics = summarize(table)
    metrics["wall_seconds"] = time.time() - start
    run.save_metrics(metrics)
    for name in args.split:
        m = metrics[name]
        print(f"{name}: {m['successes']}/{m['episodes']} = {m['success_rate']:.3f}")
    print(f"saved to {run.dir}")


if __name__ == "__main__":
    main()
