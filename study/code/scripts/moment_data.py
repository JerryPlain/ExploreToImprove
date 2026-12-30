"""Question 5, first step: every chunk boundary of every failure, with what a model may look at.

    python scripts/moment_data.py --frontier runs/transport/point_of_no_return/<run> [<more parts>] \
        --recheck runs/transport/recheck_points/<run> --retest runs/transport/repeat_rescues/<run> [<more parts>] \
        --tag r0_soe_s233

For every chunk boundary of every failed episode, the simulator is restored and, as the policy would
see it:

    features         the policy's observation features and SOE's mu and sigma
    samples          8 chunks the policy samples there with its own seed stream ("dispersion"), never
                     executed; their disagreement (where.dispersion)
    true state       from the recorded observations, no restoring needed (for the upper bound only)

The outcomes of the attempts are joined where they exist (where.label_states); the frontier (point of no
return) of each failure is its answer. Nothing is executed.

Writes tables/states.csv (one row per state: failure, t, frontier, outcomes), data/moment_data.npz (per
state: cond, mu, sigma, samples, dispersion, privileged), metrics.json (counts, restore check).
"""

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfimprove import frontier as F
from selfimprove import policy as P
from selfimprove import task
from selfimprove import where as W
from selfimprove.config import load_config
from selfimprove.runs import Run

SAMPLES = 8  # chunks sampled per state


def _concat(paths, name):
    return pd.concat([pd.read_csv(Path(p) / "tables" / f"{name}.csv") for p in paths], ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frontier", nargs="+", required=True, help="runs of point_of_no_return.py, one per part")
    ap.add_argument("--recheck", required=True, help="run of recheck_points.py")
    ap.add_argument("--retest", nargs="+", required=True, help="runs of repeat_rescues.py, one per part")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--limit", type=int, help="dry runs only: at most this many failures")
    args = ap.parse_args()
    if args.limit and not args.debug:
        raise SystemExit("--limit is for dry runs (--debug) only")

    fc = yaml.safe_load((Path(args.frontier[0]) / "config.yaml").read_text())
    failures = _concat(args.frontier, "failures").sort_values("index").reset_index(drop=True)
    if args.limit:
        failures = failures.head(args.limit)
    chunk, horizon = fc["chunk"], fc["horizon"]
    cfg = load_config(fc["config"])
    run = Run(
        cfg["task"]["name"],
        "moment_data",
        args.tag,
        {
            "frontier": args.frontier,
            "recheck": args.recheck,
            "retest": args.retest,
            "samples": SAMPLES,
            "failures": int(len(failures)),
            **{k: fc[k] for k in ("config", "rollouts_run", "checkpoint", "chunk", "horizon")},
        },
        inputs=[fc["checkpoint"]],
        debug=args.debug,
    )
    P.make_deterministic()
    env = task.make_env(cfg["task"]["dataset"], cfg["policy"]["obs"], absolute=True)
    policy = P.load_policy(fc["checkpoint"], device=torch.device(cfg["device"]))
    model = policy.model
    low_dim = [k for k, m in cfg["policy"]["obs"].items() if m["type"] == "low_dim"]

    rows, cond, mu, sigma, samples, disp, priv = [], [], [], [], [], [], []
    restore_diff, start = 0.0, time.time()
    for f in failures.itertuples():
        with open(Path(fc["rollouts_run"]) / "data" / "episodes" / f.split / f"{f.index:04d}.pkl", "rb") as fh:
            ep = pickle.load(fh)["episode"]
        seg = ep.segment
        for t in range(0, min(horizon, seg.start_step + len(seg.states)), chunk):
            snap = seg.snapshot(t)
            obs = task.load_scene(env, ep.model_xml, snap.state, snap.aux)
            restore_diff = max(
                restore_diff, max(float(np.abs(np.asarray(obs[k]) - np.asarray(seg.obs[t][k])).max()) for k in low_dim)
            )
            with torch.no_grad():
                batch = {
                    k: torch.as_tensor(np.asarray(obs[k]), dtype=torch.float32, device=policy.device)[None]
                    for k in model.obs_meta
                }
                c = model.encoder(batch)
                m, s = model.exploration.describe(c)
            cond.append(c[0].cpu().numpy()), mu.append(m[0].cpu().numpy()), sigma.append(s[0].cpu().numpy())
            chunks = np.stack(
                [policy.predict_chunk(obs, t, F.stream(ep.seed, t, k, "dispersion")) for k in range(SAMPLES)]
            )
            samples.append(chunks), disp.append(W.dispersion(chunks))
            priv.append(
                W.privileged(seg.obs[t], seg.obs[t - chunk] if t >= chunk else None, t, horizon, cfg["task"]["arms"])
            )
            rows.append(
                {"split": f.split, "index": f.index, "t": t, "frontier": f.frontier, "time_limited": f.time_limited}
            )
        print(f"failure {f.index}: {len(rows)} states, {time.time() - start:.0f} s", flush=True)

    states = pd.DataFrame(rows)
    states["state"] = np.arange(len(states))
    states["past_frontier"] = states.t >= states.frontier
    states = W.label_states(
        states,
        _concat(args.frontier, "measured"),
        _concat(args.frontier, "attempts"),
        pd.read_csv(Path(args.recheck) / "tables" / "attempts.csv"),
        _concat(args.retest, "attempts"),
    )
    run.save_table("states", states)
    np.savez_compressed(
        run.data / "moment_data.npz",
        cond=np.stack(cond),
        mu=np.stack(mu),
        sigma=np.stack(sigma),
        samples=np.stack(samples),
        dispersion=np.stack(disp),
        privileged=np.stack(priv),
    )
    metrics = {
        "failures": int(len(failures)),
        "states": int(len(states)),
        "measured_states": int((states.measured_n > 0).sum()),
        "perturbed_states": int((states.soe_one_n > 0).sum()),
        "perturbed_again_states": int((states.fresh_n > 0).sum()),
        "recheck_states": int((states.recheck_n > 0).sum()),
        "max_restored_low_dim_difference": restore_diff,
        "dims": {"cond": int(cond[0].size), "mu": int(mu[0].size), "privileged": int(priv[0].size)},
        "seconds": round(time.time() - start),
    }
    run.save_metrics(metrics)
    print(metrics)
    print(f"saved to {run.dir}")


if __name__ == "__main__":
    main()
