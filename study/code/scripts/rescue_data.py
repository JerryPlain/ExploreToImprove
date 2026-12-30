"""Question 4, first step: every perturbation tried so far, with its state and its outcome.

    python scripts/rescue_data.py --frontier runs/transport/point_of_no_return/<run> [<more parts>] \
        --recheck runs/transport/recheck_points/<run> --retest runs/transport/repeat_rescues/<run> [<more parts>] \
        --transfer runs/transport/borrow_rescues/<run> [<more parts>] --tag r0_soe_s233

Every attempt of questions 1 to 3 that starts with one chunk at a point where point_of_no_return.py
perturbed becomes a row (state, candidate chunk, outcome):

    soe_one, fresh       a newly drawn latent noise (point_of_no_return.py; repeat_rescues.py)
    same_eps             a stored latent noise, the chunk generated again (repeat_rescues.py)
    replay               a stored chunk executed as recorded (repeat_rescues.py)
    borrowed(_cond)      another failure's stored latent noise (borrow_rescues.py)
    reseed(_fresh)       the policy's own chunk, no perturbation (point_of_no_return.py; recheck_points.py)

The runs store the outcome, the seed stream and, for successes only, the actions; so the first chunk
of each attempt is generated again from its saved state and seed stream (and its given latent noise),
which gives back the executed chunk. Nothing is executed. ``soe_all`` attempts are left out: they keep
perturbing after the first chunk.

Writes tables/states.csv (one row per state: failure, t, frontier position), tables/attempts.csv
(one row per attempt, with its state's row number), data/rescue_data.npz (per state: the policy's
observation features, SOE's mu and sigma; per attempt: the chunk as the policy gives it, the latent
noise eps, the latent z), metrics.json (counts and the checks: eps against the recorded ones, chunks
against the recorded actions of successes).
"""

import argparse
import ast
import gzip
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
from selfimprove.config import load_config
from selfimprove.runs import Run

POINT = ["split", "index", "t"]
SOURCES = ["point_of_no_return", "repeat_rescues", "borrow_rescues", "recheck_points"]  # the order of the rows


def _concat(paths, name):
    return pd.concat(
        [pd.read_csv(Path(p) / "tables" / f"{name}.csv").assign(run=str(p)) for p in paths], ignore_index=True
    )


def _row(source, a, k, given, **more):
    """Attempt ``a`` of a run's table: where it comes from, its try ``k`` and the stored noise it was ``given``."""
    return {
        "source": source,
        "split": a.split,
        "index": a.index,
        "t": a.t,
        "arm": a.arm,
        "k": k,
        "seed_stream": a.seed_stream,
        "success": a.success,
        "cost": a.cost,
        "given": given,
        **more,
    }


def _stored_eps(frontier_runs, split, index, t, k):
    """The latent noise and the actions of a rescue that point_of_no_return.py stored."""
    for r in frontier_runs:
        path = Path(r) / "data" / "successes" / f"{split}_{int(index):04d}" / f"t{int(t):03d}_soe_one_k{int(k)}.pkl.gz"
        if path.exists():
            with gzip.open(path) as f:
                rec = pickle.load(f)
            return rec["eps"][0], rec["actions"]
    raise SystemExit(f"stored chunk not found: {split} {index} t{t} k{k}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frontier", nargs="+", required=True, help="runs of point_of_no_return.py, one per part")
    ap.add_argument("--recheck", required=True, help="run of recheck_points.py")
    ap.add_argument("--retest", nargs="+", required=True, help="runs of repeat_rescues.py, one per part")
    ap.add_argument("--transfer", nargs="+", required=True, help="runs of borrow_rescues.py, one per part")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--limit", type=int, help="dry runs only: at most this many states")
    args = ap.parse_args()
    if args.limit and not args.debug:
        raise SystemExit("--limit is for dry runs (--debug) only")

    fc = yaml.safe_load((Path(args.frontier[0]) / "config.yaml").read_text())
    first, points = (_concat(args.frontier, n) for n in ("attempts", "points"))
    states = points[points.position != "no_frontier"][POINT + ["position"]].drop_duplicates()
    states = states.sort_values(["index", "t"]).reset_index(drop=True)
    if args.limit:
        states = states.head(args.limit)
    states["state"] = np.arange(len(states))

    # every attempt that starts with one chunk at these states, with what the chunk was made from
    rows = []
    for a in first[first.arm.isin(["soe_one", "reseed"])].itertuples():
        rows.append(_row("point_of_no_return", a, a.k, None))
    for a in pd.read_csv(Path(args.recheck) / "tables" / "attempts.csv").itertuples():
        rows.append(_row("recheck_points", a, a.k, None))
    for a in _concat(args.retest, "attempts").itertuples():
        given = None if a.arm == "fresh" else ("stored", a.split, a.index, a.t, a.stored_k)
        rows.append(_row("repeat_rescues", a, a.r, given, stored_k=a.stored_k))
    borrowed = _concat(args.transfer, "borrowed").set_index(POINT)
    for a in _concat(args.transfer, "attempts").itertuples():
        b = borrowed.loc[(a.split, a.index, a.t)]
        key = "ms" if a.arm == "borrowed" else "cond"
        given = ("stored", b[f"{key}_from_split"], b[f"{key}_from_index"], b[f"{key}_from_t"], b[f"{key}_stored_k"])
        rows.append(_row("borrow_rescues", a, a.r, given))
    attempts = pd.DataFrame(rows).merge(states[POINT + ["state", "position"]], on=POINT)
    attempts["source"] = pd.Categorical(attempts.source, categories=SOURCES, ordered=True)
    attempts = attempts.sort_values(["state", "source", "arm", "k"]).reset_index(drop=True)

    cfg = load_config(fc["config"])
    run = Run(
        cfg["task"]["name"],
        "rescue_data",
        args.tag,
        {
            "frontier": args.frontier,
            "recheck": args.recheck,
            "retest": args.retest,
            "transfer": args.transfer,
            "states": int(len(states)),
            "attempts": int(len(attempts)),
            **{k: fc[k] for k in ("config", "rollouts_run", "checkpoint", "chunk", "soe_scale")},
        },
        inputs=[fc["checkpoint"]],
        debug=args.debug,
    )
    P.make_deterministic()
    env = task.make_env(cfg["task"]["dataset"], cfg["policy"]["obs"], absolute=True)
    policy = P.load_policy(fc["checkpoint"], device=torch.device(cfg["device"]))
    model, alpha, chunk = policy.model, fc["soe_scale"], fc["chunk"]
    drawn = {}
    for r in args.frontier:
        with np.load(Path(r) / "data" / "eps.npz") as z:
            drawn.update({k: z[k] for k in z.files})

    n = len(attempts)
    chunks = np.zeros((n, chunk, cfg["policy"]["action_dim"]))  # float64, as the recorded actions
    eps = np.full((n, model.latent_dim), np.nan, dtype=np.float32)
    zs = np.full((n, model.latent_dim), np.nan, dtype=np.float32)
    cond, mu, sigma = [], [], []
    checks = {"eps_matches_record": [0, 0], "chunk_matches_recorded_success": [0, 0], "max_chunk_difference": 0.0}
    for st in states.itertuples():
        with open(Path(fc["rollouts_run"]) / "data" / "episodes" / st.split / f"{st.index:04d}.pkl", "rb") as f:
            ep = pickle.load(f)["episode"]
        snap = ep.segment.snapshot(int(st.t))
        obs = task.load_scene(env, ep.model_xml, snap.state, snap.aux)
        with torch.no_grad():
            batch = {
                k: torch.as_tensor(np.asarray(obs[k]), dtype=torch.float32, device=policy.device)[None]
                for k in model.obs_meta
            }
            c = model.encoder(batch)
            s_mu, s_sigma = (x[0].cpu().numpy() for x in model.exploration.describe(c))
        cond.append(c[0].cpu().numpy()), mu.append(s_mu), sigma.append(s_sigma)
        for i in attempts.index[attempts.state == st.state]:
            a = attempts.loc[i]
            stream = ast.literal_eval(a.seed_stream)
            recorded = None
            if a.arm in ("reseed", "reseed_fresh"):
                chunks[i] = policy.predict_chunk(obs, int(a.t), stream)
                continue
            given = None
            if a.given is not None:
                given, recorded = _stored_eps(args.frontier, *a.given[1:])
            if a.arm == "replay":  # of a rescue shorter than a chunk, the last action is repeated
                chunks[i], e = recorded[np.minimum(np.arange(chunk), len(recorded) - 1)], given
            else:
                chunks[i] = policy.predict_chunk(obs, int(a.t), stream, "soe", alpha, eps=given)
                e = policy.last_eps
            eps[i], zs[i] = e, s_mu + s_sigma * e * alpha
            if a.arm == "soe_one":
                key = f"{a['index']}_{a.t}_soe_one_{a.k}"
                checks["eps_matches_record"][0] += int(np.array_equal(drawn[key][0], e))
                checks["eps_matches_record"][1] += 1
                if a.success:
                    _, rec_actions = _stored_eps(args.frontier, a.split, a["index"], a.t, a.k)
                    n_rec = min(chunk, len(rec_actions))
                    diff = float(np.abs(chunks[i][:n_rec] - rec_actions[:n_rec]).max())
                    checks["chunk_matches_recorded_success"][0] += int(diff == 0.0)
                    checks["chunk_matches_recorded_success"][1] += 1
                    checks["max_chunk_difference"] = max(checks["max_chunk_difference"], diff)
        print(f"state {st.state + 1}/{len(states)}", flush=True)

    attempts["given"] = attempts["given"].astype(str)
    run.save_table("states", states)
    run.save_table("attempts", attempts)
    np.savez_compressed(
        run.data / "rescue_data.npz",
        state_cond=np.stack(cond),
        state_mu=np.stack(mu),
        state_sigma=np.stack(sigma),
        chunk=chunks,
        eps=eps,
        z=zs,
    )
    by = attempts.groupby("arm")
    mixed = (
        attempts[attempts.arm.isin(["soe_one", "fresh", "same_eps", "borrowed", "borrowed_cond"])]
        .groupby("state")
        .success
    )
    run.save_metrics(
        {
            "states": int(len(states)),
            "failures": int(states["index"].nunique()),
            "attempts": int(n),
            "by_arm": {k: {"attempts": int(len(g)), "rate": float(g.success.mean())} for k, g in by},
            "states_with_both_outcomes_among_perturbations": int(
                ((mixed.sum() > 0) & (mixed.sum() < mixed.count())).sum()
            ),
            "checks": checks,
        }
    )
    print(checks)
    print(f"saved to {run.dir}")


if __name__ == "__main__":
    main()
