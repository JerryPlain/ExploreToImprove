"""Draw the fixed sets of initial states (the scenes of the study) and save them.

    python scripts/make_splits.py --config square_lowdim --tag v1                        # all splits in the config
    python scripts/make_splits.py --config square_lowdim --tag try --debug --only debug  # just the debug split

Every initial state is saved in full (scene XML, MuJoCo state, hidden state) to ``data/<split>.pkl``;
tables/initial_states.csv lists where every object in use starts in each (the scene's free bodies,
task.object_poses). Physics only: needs no GPU.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfimprove import splits, task
from selfimprove.config import load_config
from selfimprove.runs import Run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--only", nargs="+", help="draw only these splits")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    chosen = {k: v for k, v in cfg["splits"].items() if not args.only or k in args.only}
    run = Run(
        cfg["task"]["name"],
        "splits",
        args.tag,
        {"config": args.config, "splits": chosen},
        inputs=[cfg["task"]["dataset"]],
        debug=args.debug,
    )
    env = task.make_env(cfg["task"]["dataset"], cfg["policy"]["obs"], absolute=True, images=False)  # physics only

    rows = []
    for name, (split_id, size) in chosen.items():
        states = {}
        for index in range(size):
            init = splits.draw(env, split_id, index)
            states[index] = init
            objects = task.object_poses(env)
            rows.append(
                {
                    "split": name,
                    "split_id": split_id,
                    "index": index,
                    "seed": splits.initial_state_seed(split_id, index),
                    **{f"{o}_{a}": p[i] for o, p in objects.items() for i, a in enumerate("xyz")},
                }
            )
        splits.save(run.data / f"{name}.pkl", states)
        print(f"{name}: {size} initial states")

    table = pd.DataFrame(rows)
    run.save_table("initial_states", table)
    xy = [c for c in table if c.endswith(("_x", "_y"))]
    unique = len(np.unique(table[xy].round(6).to_numpy(), axis=0))
    run.save_metrics(
        {"sizes": {k: v[1] for k, v in chosen.items()}, "distinct_object_positions": unique, "total": len(table)}
    )
    print(f"saved to {run.dir}")


if __name__ == "__main__":
    main()
