"""The training data of a task: absolute actions, and images for policies that look through cameras.

    python scripts/make_dataset.py --task square --kind mh --low-dim --tag mh_lowdim_abs
    python scripts/make_dataset.py --task square --tag image_abs
    python scripts/make_dataset.py --task transport --soe-clone third_party/SOE --tag image_abs

Reads robomimic's ``datasets/<task>/<kind>/low_dim_v141.hdf5`` (``ph``: demonstrations of one skilled
person, ``mh``: of several people) and writes ``low_dim_v141_abs_6drot.hdf5`` (``--low-dim``) or
``image_v141_abs_6drot.hdf5`` next to it:

1. Images (not with ``--low-dim``), rendered again from the recorded simulator states by robomimic's
   own script dataset_states_to_obs.py, with the task's cameras at 84 x 84 pixels. Needs a GPU (EGL).
   robomimic's script knows the wrist camera of the first arm only. For `Transport`, give the folder of
   your clone of SOE (https://github.com/EricJin2002/SOE) with ``--soe-clone``: its copy of the script
   (simulation/dataset_states_to_obs.py) also knows the second arm's. The study made all its images with
   SOE's copy at commit 4d4f069. That repository has no licence, so nothing of it is copied here.
2. Every delta action replaced by its absolute counterpart (selfimprove/actions.py, ``convert``, which
   also names a fault in the first step of `Transport`). The masks, among them ``core_20``
   (scripts/make_demo_subset.py), come along from the low-dim file.
3. Checks of every demonstration, kept in tables/demos.csv: the one-step errors with the delta and the
   absolute actions, and whether the demonstration succeeds when run open loop from its first state
   with each. The file is written only if every one-step error is within bounds (the direct check of the
   conversion) and the absolute actions succeed open loop at least as often as the delta actions.
   Single demonstrations may go either way: a long open-loop run amplifies the tiny differences between
   the two controllers (`Square`, ph: 193 delta and 198 absolute successes, and one demonstration that
   succeeds only with the delta actions).

The intermediate image file with delta actions is deleted at the end (nothing uses it).
"""

import argparse
import os
import shutil
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

# images are rendered on the GPU, which robosuite has to know when it is imported
if not {"--low-dim", "--help", "-h"} & set(sys.argv[1:]):
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"

import h5py
import pandas as pd
import robomimic

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfimprove import actions as A
from selfimprove.config import ROOT
from selfimprove.runs import Run

RENDERER = Path(robomimic.__path__[0]) / "scripts" / "dataset_states_to_obs.py"
STUDY_COMMIT = "4d4f069"  # of SOE's clone, for the study's images
CAMERAS = {  # robomimic's choice (its scripts/extract_obs_from_raw_datasets.sh)
    "square": ["agentview", "robot0_eye_in_hand"],
    "transport": ["shouldercamera0", "shouldercamera1", "robot0_eye_in_hand", "robot1_eye_in_hand"],
}
SIZE = 84
MAX_STEP_POS_ERROR = 0.01  # m; a one-step error of the absolute actions above this means a wrong conversion
MAX_STEP_ROT_ERROR = 0.05  # rad


def _convert_and_check(job):
    """Convert and check a chunk of demonstrations; one environment pair per worker."""
    path, names = job
    env, abs_env = A.make_env(path, absolute=False), A.make_env(path, absolute=True)
    out = []
    with h5py.File(path, "r") as f:
        for name in names:
            g = f[f"data/{name}"]
            states, delta, xml = g["states"][()], g["actions"][()], g.attrs["model_file"]
            pos, quat = g["obs/robot0_eef_pos"][()], g["obs/robot0_eef_quat"][()]
            absolute = A.convert(env, states, delta)
            row = {"demo": name, "steps": len(delta)}
            for kind, acts, e, is_abs in (("delta", delta, env, False), ("abs", absolute, abs_env, True)):
                err = A.step_errors(e, states, acts, pos, quat, is_abs)
                row.update(
                    {
                        f"{kind}_step_pos": err["pos"],
                        f"{kind}_step_rot": err["rot"],
                        f"{kind}_replay_success": A.replay_success(e, xml, states, acts, is_abs),
                    }
                )
            out.append((row, absolute))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(CAMERAS))
    ap.add_argument("--kind", choices=("ph", "mh"), default="ph", help="demonstrations of one person or of several")
    ap.add_argument(
        "--low-dim", action="store_true", help="no images: absolute actions into a copy of the low-dim file"
    )
    ap.add_argument(
        "--soe-clone", type=Path, help="render with the script of this clone of SOE's repository (Transport needs it)"
    )
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    args = ap.parse_args()

    folder = ROOT / "datasets" / args.task / args.kind
    source = folder / "low_dim_v141.hdf5"
    final = folder / ("low_dim_v141_abs_6drot.hdf5" if args.low_dim else "image_v141_abs_6drot.hdf5")
    images = None if args.low_dim else folder / "image_v141.hdf5"
    for p in (images, final):
        if p is not None and p.exists():
            raise SystemExit(f"{p} exists; delete it first")
    settings = {
        "source": str(source),
        "kind": args.kind,
        "output": str(final),
        "low_dim": args.low_dim,
        "workers": args.workers,
        "max_step_pos_error": MAX_STEP_POS_ERROR,
        "max_step_rot_error": MAX_STEP_ROT_ERROR,
    }
    if not args.low_dim:
        renderer, commit = RENDERER, None
        if args.soe_clone:
            renderer = args.soe_clone.resolve() / "simulation" / "dataset_states_to_obs.py"
            commit = subprocess.run(
                ["git", "-C", str(args.soe_clone), "rev-parse", "--short=7", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            if commit != STUDY_COMMIT:
                print(f"note: the clone is at {commit}; the study's images were made at {STUDY_COMMIT}", flush=True)
        elif any(c.startswith("robot1") for c in CAMERAS[args.task]):
            raise SystemExit(
                "robomimic's script has no wrist camera for the second arm: give a clone of SOE with --soe-clone"
            )
        if not renderer.exists():
            raise SystemExit(f"{renderer} not found; robomimic has to be installed from a clone (pip install -e)")
        render = [
            sys.executable,
            str(renderer),
            "--done_mode",
            "0",
            "--dataset",
            str(source),
            "--output_name",
            images.name,
            "--camera_names",
            *CAMERAS[args.task],
            "--camera_height",
            str(SIZE),
            "--camera_width",
            str(SIZE),
        ]
        settings.update(
            {"soe_commit": commit, "render_command": render[1:], "cameras": CAMERAS[args.task], "size": SIZE}
        )
    run = Run(args.task, "dataset", args.tag, settings, inputs=[source])

    if not args.low_dim:
        print(f"1. rendering images with {renderer}", flush=True)
        subprocess.run(render, check=True, cwd=renderer.parent)

    print("2-3. converting actions and checking every demonstration", flush=True)
    with h5py.File(source, "r") as f:
        names = sorted(f["data"].keys(), key=lambda k: int(k[5:]))
    chunks = [(str(source), names[i :: args.workers]) for i in range(args.workers)]
    with Pool(args.workers) as pool:
        results = [r for part in pool.map(_convert_and_check, chunks) for r in part]
    table = pd.DataFrame([r for r, _ in results]).sort_values("demo", key=lambda c: c.str[5:].astype(int))
    run.save_table("demos", table)
    summary = {
        "demos": len(table),
        "delta_replay_success": int(table.delta_replay_success.sum()),
        "abs_replay_success": int(table.abs_replay_success.sum()),
        "abs_step_pos_max": float(table.abs_step_pos.max()),
        "abs_step_rot_max": float(table.abs_step_rot.max()),
        "delta_step_pos_max": float(table.delta_step_pos.max()),
        "delta_step_rot_max": float(table.delta_step_rot.max()),
    }
    print(summary, flush=True)
    failed = table[(table.abs_step_pos > MAX_STEP_POS_ERROR) | (table.abs_step_rot > MAX_STEP_ROT_ERROR)]
    if len(failed) or summary["abs_replay_success"] < summary["delta_replay_success"]:
        run.save_metrics({**summary, "written": False, "step_error_too_large": failed.demo.tolist()})
        raise SystemExit(
            f"checks failed (one-step errors of {failed.demo.tolist()}, open-loop successes "
            f"{summary['abs_replay_success']} absolute vs {summary['delta_replay_success']} delta); nothing written"
        )
    summary["only_delta_succeeds"] = table[table.delta_replay_success & ~table.abs_replay_success].demo.tolist()
    summary["only_abs_succeeds"] = table[~table.delta_replay_success & table.abs_replay_success].demo.tolist()

    print("4. writing the absolute actions", flush=True)
    absolute = {r["demo"]: a for r, a in results}
    shutil.copy(source if args.low_dim else images, final)
    with h5py.File(final, "r+") as out:
        for name, acts in absolute.items():
            del out[f"data/{name}/actions"]
            out[f"data/{name}"].create_dataset("actions", data=acts)
        out["data"].attrs["actions"] = "absolute: per arm 3 position, 6 rotation (rotation_6d), 1 gripper"
    with h5py.File(final, "r") as out:  # what the file now holds
        g = out[f"data/{names[0]}"]
        layout = {k: list(v.shape) + [str(v.dtype)] for k, v in g["obs"].items()}
        masks = {k: len(v) for k, v in out["mask"].items()}
        arms = 2 if args.task == "transport" else 1
        assert len(out["data"]) == len(names) and g["actions"].shape[1] == A.ABS_ARM * arms
    if images is not None:
        images.unlink()
    run.save_metrics(
        {
            **summary,
            "written": True,
            "obs_of_first_demo": layout,
            "masks": masks,
            "size_gb": round(final.stat().st_size / 1e9, 2),
        }
    )
    print(f"wrote {final} ({final.stat().st_size / 1e9:.2f} GB); masks {masks}\nsaved to {run.dir}")


if __name__ == "__main__":
    main()
