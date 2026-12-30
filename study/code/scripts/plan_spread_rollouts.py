"""How different are a policy's plans at the states it reaches itself?

    python scripts/plan_spread_rollouts.py --runs <eval runs of the policy> --tag base_300_demonstrations_rollouts

scripts/plan_spread.py measures at the states of demonstrations; the policy's own episodes, above all the
failing ones, may reach states where it is less sure. Every episode records the observation encoder's
output at each step where the policy predicted a chunk (rollout.Segment.cond), so plans can be drawn from
there directly (DiffusionPolicy.sample_from_cond): nothing runs in the simulator and no image is rendered.

From the first ``--episodes`` failed and successful episodes, every ``--every``-th prediction; at each, 10 of
the policy's own plans and 10 of SOE's (alpha = the config's soe_scale). The spread is the one of
scripts/plan_spread.py over the played steps, reported by outcome and by time in the episode (a failed
episode always runs to the step limit, so how close a state is to failing is not known here). Writes
tables/states.csv and metrics.json.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plan_spread import to_absolute
from selfimprove import actions as A
from selfimprove import policy as P
from selfimprove.config import load_config
from selfimprove.runs import Run
from selfimprove.where import dispersion

TIME_BINS = (0, 150, 300, 450, 700)


def recorded_states(runs, per_outcome, every):
    """(run, index, repeat, success, length, step, cond) at every ``every``-th prediction of the first
    ``per_outcome`` failed and successful episodes (in order of initial state and repeat)."""
    rows = []
    for run in runs:
        t = pd.read_csv(Path(run) / "tables" / "episodes.csv")
        rows += [(run, r) for r in t.itertuples()]
    rows.sort(key=lambda x: (x[1].index, x[1].repeat))
    out, taken = [], {True: 0, False: 0}
    for run, r in rows:
        if taken[bool(r.success)] >= per_outcome:
            continue
        taken[bool(r.success)] += 1
        name = f"{r.index:04d}.pkl" if r.repeat == 0 else f"{r.index:04d}_r{r.repeat}.pkl"
        with open(Path(run) / "data" / "episodes" / r.split / name, "rb") as f:
            seg = pickle.load(f)["episode"].segment
        predicted = [(seg.start_step + i, c) for i, c in enumerate(seg.cond) if c is not None]
        out += [(run, r.index, r.repeat, bool(r.success), int(r.length), s, c) for s, c in predicted[::every]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="eval runs of one policy (scripts/rollout.py)")
    ap.add_argument("--episodes", type=int, default=60, help="failed and successful episodes, each")
    ap.add_argument("--every", type=int, default=8, help="every n-th prediction of an episode")
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--states-per-call", type=int, default=6, help="states sampled together in one call")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    rc = yaml.safe_load((Path(args.runs[0]) / "config.yaml").read_text())
    if len({yaml.safe_load((Path(r) / "config.yaml").read_text())["checkpoint"] for r in args.runs}) != 1:
        raise SystemExit("the runs must come from one policy")
    cfg = load_config(rc["config"])
    device = torch.device(cfg["device"])
    P.make_deterministic()
    model, pc = P.load_model(rc["checkpoint"], device)
    model.eval()
    scale = cfg["explore"]["soe_scale"]
    run = Run(
        cfg["task"]["name"],
        "plan_spread",
        args.tag,
        {
            "runs": [str(Path(r).resolve()) for r in args.runs],
            "checkpoint": rc["checkpoint"],
            "episodes": args.episodes,
            "every": args.every,
            "count": args.count,
            "soe_scale": scale,
        },
        inputs=[rc["checkpoint"]],
        debug=args.debug,
    )
    arms = pc["action_dim"] // A.ABS_ARM
    lo, hi = A.bounds(pc["position_min"], pc["position_max"], arms)
    first = model.obs_steps - 1 if pc.get("convention", "soe") == "diffusion_policy" else 0
    if first == 0:
        raise SystemExit("SOE's convention needs each state's end-effector position, not recorded here")
    played = slice(first, first + pc["execute"])

    states = recorded_states(args.runs, args.episodes, args.every)
    rows = []
    for b in range(0, len(states), args.states_per_call):
        group = states[b : b + args.states_per_call]
        cond = torch.as_tensor(np.stack([s[-1] for s in group]), dtype=torch.float32, device=device)
        cond = cond.repeat_interleave(args.count, dim=0)
        spread = {}
        for i, (kind, explore) in enumerate((("own", None), ("soe", "soe"))):
            torch.manual_seed(P.derive_seed((group[0][1], group[0][2], group[0][5]), i))
            targets = model.sample_from_cond(cond, explore, scale if explore else None).cpu().numpy()
            chunks = to_absolute(targets, pc, None, lo, hi).reshape(len(group), args.count, *targets.shape[1:])
            spread[kind] = [1000 * dispersion(c[:, played])[0] for c in chunks]
        for j, (r, index, repeat, success, length, step, _) in enumerate(group):
            rows.append(
                {
                    "run": Path(r).name,
                    "index": index,
                    "repeat": repeat,
                    "success": success,
                    "length": length,
                    "step": step,
                    "own_mm": spread["own"][j],
                    "soe_mm": spread["soe"][j],
                }
            )
        print(rows[-1], flush=True)

    table = pd.DataFrame(rows)
    table["time"] = pd.cut(table.step, TIME_BINS, right=False).astype(str)
    run.save_table("states", table)
    metrics = {"states": len(table), "episodes": int(table.groupby(["run", "index", "repeat"]).ngroups)}
    for outcome, part in table.groupby("success"):
        key = "success" if outcome else "failure"
        metrics[key] = {
            "own_mm": float(part.own_mm.median()),
            "soe_mm": float(part.soe_mm.median()),
            "by_time": {
                t: {"own_mm": float(p.own_mm.median()), "soe_mm": float(p.soe_mm.median()), "states": len(p)}
                for t, p in part.groupby("time")
            },
        }
    run.save_metrics(metrics)
    print(table.groupby(["success", "time"])[["own_mm", "soe_mm"]].median().round(2).to_string())
    print(f"saved to {run.dir}")


if __name__ == "__main__":
    main()
