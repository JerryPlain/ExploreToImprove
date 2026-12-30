"""Retry every failed practice episode from its start; the successful retries become training data.

    python scripts/rerun_failures.py --config square_image_20 --checkpoint <ckpt> --rollouts <pool rollouts run> \
        --explore soe --round 1 --tag r1_soe_s233
    python scripts/rerun_failures.py --config square_lowdim --checkpoint <ckpt> --rollouts <pool rollouts run> \
        --explore none --select plain10 --scorer <train_verifier run>/data/verifier.pt --round 1 --tries 10 \
        --tag teacher1

This is how SOE collects its data: every failed practice episode is run ``--tries`` (5) times again from
the same initial state, exploring for the whole episode. ``--explore`` is SOE's exploration path
(``soe``), SIME's noise on the condition (``sime``), or none (plain retries); the noise scale is the
config's unless ``--scale`` overrides it. ``--scale 0`` takes SOE's path without noise (the latent's mean,
decoded).

Rerun ``k`` of the failure at practice scene ``index`` in round ``r`` uses its own seed stream
``(split_id, index, r, k)``, so that every retry can be reproduced on its own. ``--first-try`` starts k
later, to add retries to an earlier run with the same streams.

Ways to explore only now and then, with ``--explore soe``: ``--coin`` explores each chunk with
probability 1/2 (verifier.CoinFlip) and ``--soe-every N`` only the chunks predicted at multiples of N
steps (verifier.Periodic); the other chunks are the policy's own.

``--select`` with ``--explore none`` chooses every chunk among candidates by a trained scorer
(``--scorer``, selfimprove/verifier.py): ``plain10`` (UF-OPS: ten of the policy's own), ``mixed`` (5 own +
5 of SOE's), ``soe10`` (10 of SOE's); or, without a scorer, ``mixed_random`` (the candidates of ``mixed``,
one chosen at random). ``--scale`` then sets the noise of SOE's candidates. ``--execute N`` plays N actions
of each predicted chunk (default: the whole chunk, or what the policy was trained for). ``--no-images``
keeps no camera images (scripts/render_reruns.py can add them later).

``--rollouts`` takes several runs (a split run in parts); ``--part i --parts n`` takes every n-th
practice episode from the i-th (in order of initial state) and retries its failures, to share the work;
the pass rate then counts only this part's episodes.

Writes every retry to data/episodes/<index>_t<k>.pkl, the failed ones without their camera images (only
the successful ones are trained on), and tables/reruns.csv (one row per retry); metrics: the retries,
their successes, the failures with at least one success, and Pass@5 as SOE defines it ((successes +
failures with a successful retry) / practice episodes).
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
from selfimprove import task, vec_rollout, verifier
from selfimprove.config import load_config
from selfimprove.rollout import InitialState
from selfimprove.runs import Run, episodes_table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True, help="the policy that failed")
    ap.add_argument("--rollouts", nargs="+", required=True, help="its scored rollouts on pool (scripts/rollout.py)")
    ap.add_argument("--parts", type=int, default=1, help="split the failures into this many parts")
    ap.add_argument("--part", type=int, default=0, help="which of them this run retries")
    ap.add_argument("--explore", choices=("soe", "sime", "none"), required=True)
    ap.add_argument("--round", type=int, required=True, help="the round whose data these reruns are")
    ap.add_argument("--tries", type=int, default=5)
    ap.add_argument("--first-try", type=int, default=0, help="first k (to add reruns with the same streams)")
    ap.add_argument(
        "--select", choices=("plain10", "mixed", "soe10", "mixed_random"), help="choose every chunk among candidates"
    )
    ap.add_argument("--scorer", help="scorer saved by scripts/train_verifier.py (every --select but mixed_random)")
    ap.add_argument("--execute", type=int, help="actions played per predicted chunk (default: the whole chunk)")
    ap.add_argument("--no-images", action="store_true", help="keep no camera images")
    ap.add_argument("--scale", type=float, help="noise scale (default: the config's)")
    ap.add_argument("--coin", action="store_true", help="with --explore soe: explore each chunk with probability 1/2")
    ap.add_argument(
        "--soe-every", type=int, help="with --explore soe: explore only the chunks predicted at multiples of N steps"
    )
    ap.add_argument("--workers", type=int, default=vec_rollout.default_count(), help="reruns run together")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--limit", type=int, help="dry runs only: the first LIMIT failures")
    args = ap.parse_args()
    if args.limit and not args.debug:
        raise SystemExit("--limit is for dry runs (--debug) only")

    cfg = load_config(args.config)
    explore = None if args.explore == "none" else args.explore
    scale = (cfg["explore"][f"{explore}_scale"] if args.scale is None else args.scale) if explore else None
    if args.scale is not None and not explore and not args.select:
        raise SystemExit("--scale needs --explore soe or sime, or --select")
    if args.select and explore:
        raise SystemExit("--select needs --explore none")
    if (args.coin or args.soe_every) and explore != "soe":
        raise SystemExit("--coin and --soe-every need --explore soe")
    if args.coin and args.soe_every:
        raise SystemExit("--coin or --soe-every, not both")
    if bool(args.scorer) != (args.select not in (None, "mixed_random")):
        raise SystemExit("--scorer goes with --select plain10, mixed or soe10, and only with those")
    select_scale = (cfg["explore"]["soe_scale"] if args.scale is None else args.scale) if args.select else None
    scorer = str(Path(args.scorer).resolve()) if args.scorer else None
    tables = []
    for r in args.rollouts:
        t = episodes_table(r)
        t["rollouts"] = str(Path(r).resolve())
        tables.append(t)
    scored = pd.concat(tables).sort_values("index").reset_index(drop=True)
    if "repeat" in scored and (scored.repeat > 0).any():  # the episode files read below are repeat 0's
        raise SystemExit("--rollouts must hold one episode per initial state (runs without --repeats)")
    scored = scored.iloc[args.part :: args.parts]
    failed = scored[~scored.success].head(args.limit) if args.limit else scored[~scored.success]
    run = Run(
        cfg["task"]["name"],
        "reruns",
        args.tag,
        {
            "config": args.config,
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "rollouts_runs": [str(Path(r).resolve()) for r in args.rollouts],
            "parts": args.parts,
            "part": args.part,
            "explore": args.explore,
            "scale": scale,
            "round": args.round,
            "tries": args.tries,
            "first_try": args.first_try,
            "select": args.select,
            "scorer": scorer,
            "select_scale": select_scale,
            "coin": args.coin,
            "soe_every": args.soe_every,
            "execute": args.execute,
            "images": not args.no_images,
            "horizon": cfg["task"]["horizon"],
            "workers": args.workers,
        },
        inputs=[args.checkpoint] + ([scorer] if scorer else []),
        debug=args.debug,
    )
    (run.data / "episodes").mkdir()
    selector = None
    if args.select:  # the scorer's checkpoint stores its settings
        selector = verifier.Selector(verifier.Scorer.load(scorer) if scorer else None, args.select, select_scale)
    elif args.coin or args.soe_every:  # some chunks explore: chosen per chunk, the episode itself does not explore
        selector = verifier.CoinFlip(scale) if args.coin else verifier.Periodic(scale, args.soe_every)
        explore, scale = None, None

    jobs = []
    for row in failed.itertuples():
        with open(Path(row.rollouts) / "data" / "episodes" / row.split / f"{row.index:04d}.pkl", "rb") as f:
            ep = pickle.load(f)["episode"]
        snap = ep.segment.snapshot(0)
        init = InitialState(model_xml=ep.model_xml, state=snap.state, aux=snap.aux)
        for k in range(args.first_try, args.first_try + args.tries):
            jobs.append(
                vec_rollout.Job(
                    key=(row.index, k, run.data / "episodes" / f"{row.index:04d}_t{k}.pkl"),
                    init=init,
                    seed=(row.split_id, row.index, args.round, k),
                    horizon=cfg["task"]["horizon"],
                    explore=explore,
                    scale=scale,
                    selector=selector,
                )
            )
    print(f"{len(failed)} failed of {len(scored)} scored episodes, {len(jobs)} reruns", flush=True)

    start = time.time()
    rows = []
    if jobs:
        device = torch.device(cfg["device"])
        P.make_deterministic()
        model, policy_cfg = P.load_model(args.checkpoint, device)
        candidates = len(verifier.MODES[args.select]) if args.select and args.select != "mixed_random" else 1
        with vec_rollout.EnvPool(min(args.workers, len(jobs)), vec_rollout.TaskEnv, cfg) as pool:
            for (index, k, out), ep, seconds in vec_rollout.run_episodes(
                pool, model, policy_cfg, device, jobs, candidates=candidates, execute=args.execute
            ):
                if not ep.success or args.no_images:  # only the successful reruns are trained on
                    ep.segment.obs = [task.without_images(o) for o in ep.segment.obs]
                with open(out, "wb") as f:
                    pickle.dump({"episode": ep}, f)
                chosen = [c["kind"] for c in ep.segment.chosen if c is not None]
                rows.append(
                    {
                        "index": index,
                        "attempt": k,
                        "success": ep.success,
                        "length": ep.segment.cost,
                        "seconds": round(seconds, 2),
                        "soe_chosen": chosen.count("soe") / len(chosen) if chosen else None,
                    }
                )
    table = pd.DataFrame(rows, columns=["index", "attempt", "success", "length", "seconds", "soe_chosen"]).sort_values(
        ["index", "attempt"]
    )
    run.save_table("reruns", table)
    rescued = int(table.groupby("index").success.any().sum()) if len(table) else 0
    metrics = {
        "scored": len(scored),
        "scored_successes": int(scored.success.sum()),
        "failures": len(failed),
        "reruns": len(table),
        "rerun_successes": int(table.success.sum()),
        "failures_rescued": rescued,
        f"pass_at_{args.tries}": (int(scored.success.sum()) + rescued) / len(scored),
        "rerun_success_rate": float(table.success.mean()) if len(table) else None,
        "wall_seconds": time.time() - start,
    }
    run.save_metrics(metrics)
    print(metrics)
    print(f"saved to {run.dir}")


if __name__ == "__main__":
    main()
