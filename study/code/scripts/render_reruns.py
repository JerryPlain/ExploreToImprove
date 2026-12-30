"""Camera images of saved retries, rendered again from their simulator states.

    python scripts/render_reruns.py --runs <reruns runs> --attempts 5 --tag teacher_k5
    python scripts/render_reruns.py --runs <reruns runs with images> --check --tag check

Retries saved with ``--no-images`` (scripts/rerun_failures.py) keep the scene, every step's MuJoCo
state and the low-dim observations, but not the camera images that training needs. The observation
of step t is the one computed from state t (selfimprove/task.py: always recomputed from the simulator
state, as robomimic builds its training observations; the demonstrations' images were rendered from
their states the same way, scripts/make_dataset.py). So each successful retry's images are rendered
again: the scene is rebuilt once per episode, then each saved state is set and observed. No step is
simulated.

Without ``--check``: the successful retries (with ``--attempts K`` only k < K) are written with their
images to data/episodes/<index>_t<k>.pkl, and tables/reruns.csv lists them, so that the run can be
given to scripts/train_policy.py ``--reruns`` like the original ones. With ``--check``, on retries that
kept their images: each re-rendered observation is compared with the recorded one (low-dim keys:
largest absolute difference; each camera: largest difference and share of pixels that differ);
and, to tell the renderer's own noise from an error, every episode is rendered a second time in
fresh processes and the two renderings are compared the same way (columns ``self_*``). tables/check.csv,
one row per episode, and nothing else is kept. Needs a GPU (EGL rendering).
"""

import argparse
import multiprocessing as mp
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfimprove.config import load_config
from selfimprove.runs import Run

_ENV = {}


def _env(config):
    """One environment per worker process and config, with the config's cameras."""
    if config not in _ENV:
        from selfimprove import task

        cfg = load_config(config)
        _ENV[config] = task.make_env(cfg["task"]["dataset"], cfg["policy"]["obs"], absolute=True)
    return _ENV[config]


def render(episode, config):
    """The observations of every step of a saved episode, from its states, as the datasets store them."""
    from selfimprove import task

    env = _env(config)
    seg = episode.segment
    out = [task.storable(task.load_scene(env, episode.model_xml, seg.states[0], seg.aux[0]))]
    for state in seg.states[1 : len(seg.obs)]:
        env.env.sim.set_state_from_flattened(np.asarray(state))
        out.append(task.storable(task.observe(env)))
    return out


def compare(recorded, rendered):
    """Per episode: largest low-dim difference, and per camera the largest difference and the share
    of differing pixels."""
    row = {"steps": len(recorded)}
    low = [k for k in recorded[0] if not k.endswith("_image")]
    row["low_dim_max_diff"] = max(
        float(np.max(np.abs(np.asarray(a[k], float) - np.asarray(b[k], float))))
        for a, b in zip(recorded, rendered)
        for k in low
    )
    for k in (k for k in recorded[0] if k.endswith("_image")):
        d = np.stack([np.abs(a[k].astype(int) - b[k].astype(int)) for a, b in zip(recorded, rendered)])
        row[f"{k}_max_diff"] = int(d.max())
        row[f"{k}_pixels_differing"] = float((d.max(-1) > 0).mean())
    return row


def _job(job):
    src, dst, config, check = job
    with open(src, "rb") as f:
        blob = pickle.load(f)
    episode = blob["episode"]
    obs = render(episode, config)
    row = compare(episode.segment.obs, obs) if check else {}
    episode.segment.obs = obs
    with open(dst, "wb") as f:
        pickle.dump(blob, f)
    return row


def _again(job):
    """--check: render once more and compare with the first rendering (written to ``dst``), which is
    then removed."""
    src, dst, config, _ = job
    with open(src, "rb") as f:
        episode = pickle.load(f)["episode"]
    with open(dst, "rb") as f:
        first = pickle.load(f)["episode"].segment.obs
    dst.unlink()
    row = compare(first, render(episode, config))
    return {f"self_{k}": v for k, v in row.items() if k != "steps"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="scripts/rerun_failures.py runs")
    ap.add_argument("--attempts", type=int, help="only the retries k < ATTEMPTS (SOE retries each failure 5 times)")
    ap.add_argument("--check", action="store_true", help="compare with the recorded images instead of writing")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, help="dry runs only: the first LIMIT episodes")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    if args.limit and not args.debug:
        raise SystemExit("--limit is for dry runs (--debug) only")

    configs = {yaml.safe_load((Path(r) / "config.yaml").read_text())["config"] for r in args.runs}
    if len(configs) != 1:
        raise SystemExit("the runs must share one config (the cameras to render)")
    config = configs.pop()
    tables = []
    for r in args.runs:
        t = pd.read_csv(Path(r) / "tables" / "reruns.csv")
        t = t[t.success & ((t.attempt < args.attempts) if args.attempts else True)]
        t["source"] = str(Path(r).resolve())
        tables.append(t)
    table = pd.concat(tables, ignore_index=True)
    if args.limit:
        table = table.head(args.limit)
    run = Run(
        load_config(config)["task"]["name"],
        "rendered_reruns",
        args.tag,
        {
            "config": config,
            "runs": [str(Path(r).resolve()) for r in args.runs],
            "attempts": args.attempts,
            "check": args.check,
            "episodes": len(table),
        },
        debug=args.debug,
    )
    (run.data / "episodes").mkdir()
    jobs = [
        (
            Path(row.source) / "data" / "episodes" / f"{row.index:04d}_t{row.attempt:d}.pkl",
            run.data / "episodes" / f"{row.index:04d}_t{row.attempt:d}.pkl",
            config,
            args.check,
        )
        for row in table.itertuples()
    ]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        rows = pool.map(_job, jobs, chunksize=1)
    if args.check:
        with mp.get_context("spawn").Pool(args.workers) as pool:  # fresh processes for the second rendering
            again = pool.map(_again, jobs, chunksize=1)
        (run.data / "episodes").rmdir()
        check = pd.concat(
            [table[["index", "attempt", "source"]].reset_index(drop=True), pd.DataFrame(rows), pd.DataFrame(again)],
            axis=1,
        )
        run.save_table("check", check)
        metrics = {
            "episodes": len(check),
            **{c: float(check[c].max()) for c in check.columns if c.endswith("_max_diff")},
            **{c: float(check[c].mean()) for c in check.columns if c.endswith("_pixels_differing")},
        }
        run.save_metrics(metrics)
        print(pd.Series(metrics).to_string())
    else:
        run.save_table("reruns", table.drop(columns="source"))
        run.save_metrics(
            {"episodes": len(table), "per_run": {s: int((table.source == s).sum()) for s in table.source.unique()}}
        )
        print(f"{len(table)} reruns rendered")
    print(f"saved to {run.dir}")


if __name__ == "__main__":
    main()
