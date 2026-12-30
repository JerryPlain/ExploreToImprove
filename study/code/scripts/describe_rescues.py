"""Question 3, first step: a fingerprint of every moment at which a rescue was found.

    python scripts/describe_rescues.py --retest runs/transport/repeat_rescues/<run> [<more parts>] --tag r0_soe_s233

For every point (failure, t) of repeat_rescues.py, from the exact saved state: SOE's mu and sigma and
the policy's observation features, the same at the episode's own state 1, 5, 10 and 20 steps later (a
ruler for how much the state changes), and the same at every chunk boundary of the policy's successful
practice episodes (how often a rescue would be borrowed where no help is needed). No action is taken:
one forward pass of the encoder per state.

Writes data/keys.npz (arrays by name), tables/points.csv (each point and its own change after d
steps under both fingerprints), tables/success_states.csv, metrics.json (the medians of the own
change; the one after 5 steps, "ms_5", is the study's limit for calling two moments alike).
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfimprove import policy as P
from selfimprove import task
from selfimprove import transfer as T
from selfimprove.config import load_config
from selfimprove.runs import Run, episodes_table

STEPS = (1, 5, 10, 20)


@torch.no_grad()
def _fingerprint(env, policy, model_xml, snapshot):
    obs = task.load_scene(env, model_xml, snapshot.state, snapshot.aux)
    model = policy.model
    batch = {
        k: torch.as_tensor(np.asarray(obs[k]), dtype=torch.float32, device=policy.device)[None] for k in model.obs_meta
    }
    cond = model.encoder(batch)
    mu, sigma = model.exploration.describe(cond)
    return mu[0].cpu().numpy(), sigma[0].cpu().numpy(), cond[0].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retest", nargs="+", required=True, help="runs of repeat_rescues.py, one per part")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--limit", type=int, help="dry runs only: at most this many points and successful episodes")
    args = ap.parse_args()
    if args.limit and not args.debug:
        raise SystemExit("--limit is for dry runs (--debug) only")

    rc = yaml.safe_load((Path(args.retest[0]) / "config.yaml").read_text())
    points = pd.concat([pd.read_csv(Path(r) / "tables" / "stored.csv") for r in args.retest])
    points = (
        points[["split", "index", "t", "position"]].drop_duplicates().sort_values(["index", "t"]).reset_index(drop=True)
    )
    rollouts = Path(rc["rollouts_run"])
    solved = episodes_table(rollouts)
    solved = solved[solved.success].sort_values("index").reset_index(drop=True)
    if args.limit:
        points, solved = points.head(args.limit), solved.head(args.limit)

    cfg = load_config(rc["config"])
    run = Run(
        cfg["task"]["name"],
        "describe_rescues",
        args.tag,
        {
            "retest": args.retest,
            "points": int(len(points)),
            "successful_episodes": int(len(solved)),
            "steps": list(STEPS),
            **{k: rc[k] for k in ("config", "rollouts_run", "checkpoint", "chunk", "soe_scale")},
        },
        inputs=[rc["checkpoint"]],
        debug=args.debug,
    )
    P.make_deterministic()
    env = task.make_env(cfg["task"]["dataset"], cfg["policy"]["obs"], absolute=True)
    policy = P.load_policy(rc["checkpoint"], device=torch.device(cfg["device"]))
    alpha = rc["soe_scale"]

    def episode(split, index):
        with open(rollouts / "data" / "episodes" / split / f"{index:04d}.pkl", "rb") as f:
            return pickle.load(f)["episode"]

    keys, rows = {"mu": [], "sigma": [], "cond": []}, []
    for p in points.itertuples():
        ep = episode(p.split, p.index)
        here = _fingerprint(env, policy, ep.model_xml, ep.segment.snapshot(int(p.t)))
        for name, v in zip(keys, here):
            keys[name].append(v)
        row = {"split": p.split, "index": int(p.index), "t": int(p.t), "position": p.position}
        last = ep.segment.start_step + len(ep.segment.states) - 2  # last state before an action
        for d in STEPS:
            if p.t + d <= last:
                later = _fingerprint(env, policy, ep.model_xml, ep.segment.snapshot(int(p.t + d)))
                row[f"ms_{d}"] = float(T.ms_distance(here[0], here[1], later[0], later[1], alpha))
                row[f"cond_{d}"] = float(np.linalg.norm(here[2] - later[2]))
        rows.append(row)
    table = pd.DataFrame(rows)

    success = {"mu": [], "sigma": [], "cond": []}
    states = []
    for e in solved.itertuples():
        ep = episode(e.split, e.index)
        end = ep.segment.start_step + len(ep.segment.states) - 1
        for t in range(0, end, rc["chunk"]):
            for name, v in zip(success, _fingerprint(env, policy, ep.model_xml, ep.segment.snapshot(t))):
                success[name].append(v)
            states.append({"split": e.split, "index": int(e.index), "t": t})
        print(f"successful episode {e.index}: {end} steps", flush=True)

    np.savez_compressed(
        run.data / "keys.npz",
        **{f"point_{k}": np.stack(v) for k, v in keys.items()},
        **{f"success_{k}": np.stack(v) for k, v in success.items()},
    )
    run.save_table("points", table)
    run.save_table("success_states", pd.DataFrame(states))
    run.save_metrics(
        {
            "points": int(len(table)),
            "success_states": len(states),
            "median_own_change": {
                f"{k}_{d}": float(table[f"{k}_{d}"].median())
                for k in ("ms", "cond")
                for d in STEPS
                if f"{k}_{d}" in table
            },
        }
    )
    print(f"saved to {run.dir}")


if __name__ == "__main__":
    main()
