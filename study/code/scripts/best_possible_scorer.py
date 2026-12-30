"""Question 4, the ceiling: how well could the best possible scorer rank perturbations at a state?

    python scripts/best_possible_scorer.py --data runs/transport/rescue_data/<run> --tag r0_soe_s233

From the points of repeat_rescues.py in the data: per state, the success rate of fresh candidates
("fresh", 16 attempts) and the rate of the candidates that were picked by one success, repeated as
latent noise ("same_eps": the chunk generated again) and as chunk ("replay": the recorded actions). The
share of the binomial variance between candidates (selfimprove/ceiling.py) is pooled over states, with a
95 % bootstrap interval over failures; with it, the expected within-state AUC of a perfect scorer on
single outcomes, and the success of the best of 8 candidates against a random one. CPU only; no attempt
is run.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfimprove import ceiling as C
from selfimprove.config import load_config
from selfimprove.runs import Run

BOOTSTRAP = 2000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="run of rescue_data.py")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    data = Path(args.data)
    dc = yaml.safe_load((data / "config.yaml").read_text())
    attempts = pd.read_csv(data / "tables" / "attempts.csv")
    per = attempts[attempts.arm.isin(["fresh", "same_eps", "replay"])].pivot_table(
        index=["index", "state"], columns="arm", values="success", aggfunc=["mean", "count"]
    )
    per.columns = [f"{a}_{b}" for a, b in per.columns]
    per = per.dropna().reset_index()

    cfg = load_config(dc["config"])
    run = Run(
        cfg["task"]["name"],
        "best_possible_scorer",
        args.tag,
        {"data": str(data), "bootstrap": BOOTSTRAP},
        debug=args.debug,
    )
    out = {"states": int(len(per)), "failures": int(per["index"].nunique()), "fresh_rate": float(per.mean_fresh.mean())}
    rng = np.random.default_rng(0)
    failures = per["index"].unique()
    for name in ("same_eps", "replay"):
        rho = C.pooled_rho(per.mean_fresh, per.count_fresh, per[f"mean_{name}"])
        boot = []
        for _ in range(BOOTSTRAP):
            pick = rng.choice(failures, size=len(failures))
            part = pd.concat([per[per["index"] == f] for f in pick])
            boot.append(C.pooled_rho(part.mean_fresh, part.count_fresh, part[f"mean_{name}"]))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        means = per.mean_fresh.to_numpy()
        res = {
            "retest_rate": float(per[f"mean_{name}"].mean()),
            "rho": rho,
            "rho_ci95": [float(lo), float(hi)],
            "at_rho": C.simulate(means, rho),
            "at_rho_low": C.simulate(means, lo),
            "at_rho_high": C.simulate(means, hi),
        }
        out["eps" if name == "same_eps" else "chunk"] = res
    run.save_table("states", per)
    run.save_metrics(out)
    print(json.dumps(out, indent=1))
    print(f"saved to {run.dir}")


if __name__ == "__main__":
    main()
