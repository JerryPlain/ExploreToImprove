"""Question 1: where do failures stop being recoverable, and does a perturbation still rescue them?

    python scripts/point_of_no_return.py --rollouts runs/square/rollouts/<run> --tag r0_soe_s233
    ... --part 1/4                     # every fourth failure, starting with the first: four runs share the work
    ... --debug --trials 2 --perturb-trials 2 --limit 3      # dry run

The rules are in selfimprove/frontier.py and the settings in the config's ``frontier`` section. The
policy is the one that failed (the rollouts run's checkpoint); it must have SOE's exploration path. For
every failure:

0. Restore check, at every measuring step t: the restored simulator state and low-dimensional
   observation must equal the recorded ones, and one chunk of the recorded actions from there must
   give exactly the recorded states (the physics); otherwise the run stops. Images, where the rollouts
   kept them, are only compared: Transport's shoulder-camera images can differ by one intensity level
   for the same state, depending on what the renderer drew before, so a policy run from a restored
   state is not bit-identical to the original there.
1. Recoverability: from every measuring step t, the policy continues with fresh noise ("reseed")
   8, 16 or 32 times, until the Wilson interval of its success rate is clear of tau. The frontier (the
   point of no return) is found, then the chunk boundaries just before it are measured the same way and
   it is found again.
2. Perturbation: from t = 0 and the steps around the frontier, SOE's exploration for one chunk and
   then the policy ("soe_one"), and for the rest of the episode ("soe_all"), each ``perturb_trials``
   times; "reseed" too where step 1 did not measure.

Every attempt runs until success or the episode limit and is counted in environment steps. Every
attempt gets a table row; the perturbations' latent noise per exploring chunk goes to data/eps.npz;
every successful attempt is saved in full except its images (data/successes/: states, actions,
seeds, noise, and the hidden simulator state at every chunk boundary; the scene XML once per
failure in data/scenes/). Images can be rendered again from the states, as robomimic builds its
training data, and an attempt cannot always be regenerated bit for bit from its seed stream (see 0).

Outputs (tables/): restore_check.csv (step 0), measured.csv (every step measured in step 1, with its
decision), points.csv (the perturbed steps, their position relative to the frontier, and whether a
robot had touched an object by then), attempts.csv (one row per attempt), failures.csv (one row per
failure: frontier, non-monotonicity, first touch); data/eps.npz; metrics.json (the answers and what
describes them, frontier.summarize). With ``--part``, each run covers its own failures; the scripts that
go on from here take all parts together.
"""

import argparse
import gzip
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfimprove import actions as A
from selfimprove import frontier as F
from selfimprove import task, workers
from selfimprove.branch import run_branch
from selfimprove.config import load_config
from selfimprove.rollout import Correction
from selfimprove.runs import Run, episodes_table
from selfimprove.stats import wilson

# settings in which the parts of one measurement must agree
SAME = (
    "config",
    "rollouts_run",
    "checkpoint",
    "horizon",
    "chunk",
    "spacing",
    "tau",
    "trials",
    "perturb_trials",
    "soe_scale",
    "gate_rescued",
    "median_success_length",
)


# -- work done in the worker processes --------------------------------------------------------------


def _save_success(path, seg, chunk):
    """A successful attempt without images; the hidden simulator state only at chunk boundaries."""
    aux = {seg.start_step + i: a for i, a in enumerate(seg.aux) if (seg.start_step + i) % chunk == 0}
    record = {
        "start_step": seg.start_step,
        "states": np.array(seg.states),
        "actions": np.array(seg.actions),
        "actors": seg.actors,
        "seeds": seg.seeds,
        "eps": seg.eps,
        "aux": aux,
    }
    with gzip.open(path, "wb") as f:
        pickle.dump(record, f)


def _attempt(model_xml, snapshot, horizon, ep_seed, t, k, arm, chunk, scale, out_dir):
    """Run one attempt; return its table row and, for a perturbation, the noise of its exploring chunks."""
    s = F.stream(ep_seed, t, k, arm)
    corr = None
    if arm in ("soe_one", "soe_all"):
        corr = Correction(kind="soe", steps=chunk if arm == "soe_one" else horizon - t, stream=s, scale=scale)
    start = time.time()
    br = run_branch(
        workers.env(), workers.policy(), model_xml, snapshot, horizon, stream=s, correction=corr, episode_seed=ep_seed
    )
    eps = [e for e in br.segment.eps if e is not None]
    row = {
        "t": t,
        "arm": arm,
        "k": k,
        "seed_stream": str(s),
        "success": br.success,
        "cost": br.cost,
        "seconds": round(time.time() - start, 2),
    }
    if br.success:
        _save_success(Path(out_dir) / f"t{t:03d}_{arm}_k{k}.pkl.gz", br.segment, chunk)
    return row, (np.stack(eps) if eps else None)


def _check_restore(job):
    """Step 0 at one measuring step: the restored scene, and one chunk of the recorded actions from it."""
    key, model_xml, snapshot, recorded_obs, actions, states = job
    env = workers.env()
    obs = task.storable(task.load_scene(env, model_xml, snapshot.state, snapshot.aux))
    state_exact = bool(np.array_equal(task.get_state(env), snapshot.state))
    physics_exact = True
    for action, expected in zip(actions, states):
        env.step(A.to_env_action(action))
        task.observe(env)
        physics_exact = physics_exact and bool(np.array_equal(task.get_state(env), expected))
    row = {
        **key,
        "t": snapshot.step,
        "state_exact": state_exact,
        "physics_steps": len(actions),
        "physics_exact": physics_exact,
        **F.compare_observations(recorded_obs, obs),
    }
    row["ok"] = row["state_exact"] and row["physics_exact"] and row["lowdim_exact"]
    return row


def _measure(job):
    """Step 1: reseed attempts from one step, adding trials while undecided."""
    key, model_xml, snapshot, horizon, ep_seed, t, trials, tau, chunk, out_dir = job
    rows, successes = [], 0
    for n in trials:
        for k in range(len(rows), n):
            row, _ = _attempt(model_xml, snapshot, horizon, ep_seed, t, k, "reseed", chunk, None, out_dir)
            rows.append({**key, **row})
            successes += row["success"]
        decision = F.decide(successes, n, tau)
        if decision != F.UNDECIDED:
            break
    return rows, {**key, "t": t, "trials": len(rows), "successes": successes, "decision": decision}


def _single(job):
    """Step 2: one attempt of one arm."""
    key, model_xml, snapshot, horizon, ep_seed, t, k, arm, chunk, scale, out_dir = job
    row, eps = _attempt(model_xml, snapshot, horizon, ep_seed, t, k, arm, chunk, scale, out_dir)
    return {**key, **row}, eps


# -- the measurement ------------------------------------------------------------------------------


def _load_failures(rollouts, part, limit, steps):
    scored = episodes_table(rollouts)
    failed = scored[~scored.success].sort_values("index").reset_index(drop=True)
    i, n = (int(x) for x in part.split("/"))
    failed = failed.iloc[i - 1 :: n].reset_index(drop=True)
    if limit:
        failed = failed.head(limit)
    episodes, recorded = {}, {}
    for f in failed.itertuples():
        with open(rollouts / "data" / "episodes" / f.split / f"{f.index:04d}.pkl", "rb") as fh:
            ep = pickle.load(fh)["episode"]
        key = (f.split, f.index)
        recorded[key] = {t: ep.segment.obs[t] for t in steps}  # for the restore check
        ep.segment.obs = None  # the other images are not needed and would fill the memory
        episodes[key] = ep
    return scored, failed, episodes, recorded


def _run(cfg, checkpoint, n_workers, fn, jobs):
    return list(workers.run(cfg, checkpoint, min(n_workers, max(1, len(jobs))), fn, jobs)) if jobs else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True, help="scored pool rollouts of the policy (scripts/rollout.py)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--part", default="1/1", help="i/n: every n-th failure, starting with the i-th")
    ap.add_argument("--workers", type=int, default=workers.default_count())
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--trials", type=int, nargs="+", help="dry runs only: replaces the config's trial ladder")
    ap.add_argument("--perturb-trials", type=int, help="dry runs only: replaces the config's perturb_trials")
    ap.add_argument("--limit", type=int, help="dry runs only: at most this many failures")
    args = ap.parse_args()
    if (args.trials or args.perturb_trials or args.limit) and not args.debug:
        raise SystemExit("--trials, --perturb-trials and --limit are for dry runs (--debug) only")

    rollouts = Path(args.rollouts)
    rcfg = yaml.safe_load((rollouts / "config.yaml").read_text())
    cfg = load_config(rcfg["config"])
    checkpoint = rcfg["checkpoint"]
    if torch.load(checkpoint, map_location="cpu")["latent_dim"] == 0:
        raise SystemExit(f"{checkpoint} has no exploration path")
    fc = dict(cfg["frontier"])
    trials = args.trials or fc["trials"]
    perturb_trials = args.perturb_trials or fc["perturb_trials"]
    horizon, chunk, spacing, tau = cfg["task"]["horizon"], cfg["policy"]["chunk"], fc["spacing"], fc["tau"]
    scale = cfg["explore"]["soe_scale"]
    if spacing % chunk:
        raise SystemExit("the measuring steps must be chunk boundaries")

    scored, failed, episodes, recorded = _load_failures(rollouts, args.part, args.limit, F.grid(horizon, spacing))
    success_length = float(scored[scored.success].length.median())
    run = Run(
        cfg["task"]["name"],
        "point_of_no_return",
        args.tag,
        {
            "config": rcfg["config"],
            "rollouts_run": str(rollouts),
            "checkpoint": checkpoint,
            "part": args.part,
            "failures": [int(i) for i in failed["index"]],
            "horizon": horizon,
            "chunk": chunk,
            "spacing": spacing,
            "tau": tau,
            "trials": trials,
            "perturb_trials": perturb_trials,
            "soe_scale": scale,
            "gate_rescued": fc["gate_rescued"],
            "median_success_length": success_length,
            "workers": args.workers,
        },
        inputs=[checkpoint],
        debug=args.debug,
    )
    start = time.time()
    keys = {
        k: {"split": k[0], "split_id": int(failed.set_index(["split", "index"]).loc[k, "split_id"]), "index": int(k[1])}
        for k in episodes
    }
    print(f"{len(episodes)} failures of {len(scored)} scored episodes (part {args.part})", flush=True)

    # step 0: restore check at every measuring step
    jobs = [
        (
            keys[k],
            ep.model_xml,
            ep.segment.snapshot(t),
            recorded[k][t],
            ep.segment.actions[t : t + chunk],
            ep.segment.states[t + 1 : t + chunk + 1],
        )
        for k, ep in episodes.items()
        for t in F.grid(horizon, spacing)
    ]
    check = pd.DataFrame(_run(cfg, checkpoint, args.workers, _check_restore, jobs)).sort_values(["index", "t"])
    run.save_table("restore_check", check)
    if not check.ok.all():
        raise SystemExit(
            f"restore check failed at {int((~check.ok).sum())} steps; see {run.dir}/tables/restore_check.csv"
        )
    images = (
        f"images differ by at most {check.image_max_diff.max()} ({int((check.image_max_diff > 0).sum())} steps)"
        if check.image_max_diff.notna().any()
        else "images not recorded"
    )
    print(f"step 0: restore exact at all {len(check)} steps; {images} ({time.time() - start:.0f} s)", flush=True)
    for k, ep in episodes.items():
        (run.data / "successes" / f"{k[0]}_{k[1]:04d}").mkdir(parents=True)
        (run.data / "scenes").mkdir(exist_ok=True)
        (run.data / "scenes" / f"{k[0]}_{k[1]:04d}.xml").write_text(ep.model_xml)
    success_dirs = {k: str(run.data / "successes" / f"{k[0]}_{k[1]:04d}") for k in episodes}

    # when a robot first touched an object (physics only, in this process)
    env = task.make_env(cfg["task"]["dataset"], cfg["policy"]["obs"], absolute=True, images=False)
    first_touch = {}
    for k, ep in episodes.items():
        task.load_scene(env, ep.model_xml, ep.segment.states[0])
        first_touch[k] = task.first_robot_contact(env, ep.segment.states)

    # step 1: recoverability on the grid, the frontier, then the chunk boundaries just before it
    def measure(steps_by_failure):
        jobs = [
            (
                keys[k],
                episodes[k].model_xml,
                episodes[k].segment.snapshot(t),
                horizon,
                tuple(episodes[k].seed),
                t,
                trials,
                tau,
                chunk,
                success_dirs[k],
            )
            for k, steps in steps_by_failure.items()
            for t in steps
        ]
        results = _run(cfg, checkpoint, args.workers, _measure, jobs)
        return [r for rs, _ in results for r in rs], [p for _, p in results]

    attempts, measured = measure({k: F.grid(horizon, spacing) for k in episodes})
    decisions = {k: {} for k in episodes}
    for p in measured:
        decisions[(p["split"], p["index"])][p["t"]] = p["decision"]
    grid_frontier = {k: F.find_frontier(d) for k, d in decisions.items()}
    more, extra = measure({k: F.refine_steps(f, spacing, chunk) for k, f in grid_frontier.items()})
    attempts += more
    for p in extra:
        decisions[(p["split"], p["index"])][p["t"]] = p["decision"]
    measured += [{**p, "refined": True} for p in extra]
    frontier = {k: F.find_frontier(d) for k, d in decisions.items()}
    print(
        f"step 1: {len(measured)} steps measured, {sum(f is not None for f in frontier.values())} of "
        f"{len(frontier)} failures have a frontier ({time.time() - start:.0f} s)",
        flush=True,
    )

    # step 2: perturbations around the frontier (and reseed where step 1 did not measure)
    positions = {k: F.perturb_steps(frontier[k], decisions[k], spacing, horizon) for k in episodes}
    jobs = []
    for k, steps in positions.items():
        ep = episodes[k]
        for t in steps:
            arms = ["soe_one", "soe_all"] + ([] if t in decisions[k] else ["reseed"])
            for arm in arms:
                for i in range(perturb_trials):
                    jobs.append(
                        (
                            keys[k],
                            ep.model_xml,
                            ep.segment.snapshot(t),
                            horizon,
                            tuple(ep.seed),
                            t,
                            i,
                            arm,
                            chunk,
                            scale,
                            success_dirs[k],
                        )
                    )
    eps = {}
    for row, e in _run(cfg, checkpoint, args.workers, _single, jobs):
        attempts.append(row)
        if e is not None:
            eps[f"{row['index']}_{row['t']}_{row['arm']}_{row['k']}"] = e
    print(f"step 2: {len(jobs)} attempts ({time.time() - start:.0f} s)", flush=True)

    # tables
    attempts = pd.DataFrame(attempts).sort_values(["index", "t", "arm", "k"]).reset_index(drop=True)
    run.save_table("attempts", attempts)
    np.savez_compressed(run.data / "eps.npz", **eps)
    measured = pd.DataFrame(measured)
    measured["refined"] = measured.get("refined", False)
    measured["refined"] = measured["refined"].fillna(False).astype(bool)
    run.save_table("measured", measured.sort_values(["index", "t"]))
    points = pd.DataFrame(
        [
            {**keys[k], "t": t, "position": pos, "touched": first_touch[k] is not None and first_touch[k] <= t}
            for k, steps in positions.items()
            for t, pos in steps.items()
        ]
    )
    run.save_table("points", points.sort_values(["index", "t"]))
    fail_rows = []
    for k in episodes:
        f = frontier[k]
        k0, n0 = _counts(attempts, k, 0)
        fail_rows.append(
            {
                **keys[k],
                "horizon": horizon,
                "frontier": _nan(f),
                "grid_frontier": _nan(grid_frontier[k]),
                "nonmonotone": F.nonmonotone(decisions[k]),
                "first_touch": _nan(first_touch[k]),
                "steps_left_at_frontier": np.nan if f is None else horizon - f,
                "time_limited": f is not None and horizon - f < success_length,
                "measured_steps": len(decisions[k]),
                "reseed_rate_at_0": k0 / n0,
                "reseed_upper_bound_at_0": wilson(k0, n0)[1],
            }
        )
    failures = pd.DataFrame(fail_rows).sort_values("index").reset_index(drop=True)
    run.save_table("failures", failures)
    metrics = F.summarize(attempts, points, failures, fc["gate_rescued"])
    metrics["image_noise_after_restore"] = F.image_noise(check)
    metrics["part"] = args.part
    metrics["wall_seconds"] = time.time() - start
    run.save_metrics(metrics)
    print({k: metrics[k] for k in ("failures", "with_frontier", "rescued_share")}, flush=True)
    print(f"saved to {run.dir}")


def _counts(attempts, key, t):
    part = attempts[
        (attempts.split == key[0]) & (attempts["index"] == key[1]) & (attempts.t == t) & (attempts.arm == "reseed")
    ]
    return int(part.success.sum()), len(part)


def _nan(x):
    """None as NaN, so that the column stays numeric."""
    return np.nan if x is None else float(x)


if __name__ == "__main__":
    main()
