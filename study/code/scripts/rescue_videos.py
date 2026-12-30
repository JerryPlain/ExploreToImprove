"""Videos of rescued failures next to the original failed episode, to see what a rescue does.

    python scripts/rescue_videos.py --runs runs/square/point_of_no_return/<run> [<more parts>] --tag r0_soe_s233
    ... --count 6 --position recover --cameras birdview agentview

For each chosen rescue (a successful "soe_one" attempt of point_of_no_return.py at a point of the given
position, preferring failures whose frontier lies mid-episode, one per failure), one video: left the
policy alone (the recorded failed episode), right the same episode up to the rescue step and the rescued
continuation from there; the perturbed chunk is framed in red. With several cameras, each side shows
their views one above the other (one view of `Transport`'s long table is either too far away or cuts off
a bin). Both sides start a little before the rescue step and end when the longer one ends (the shorter
one holds its last frame). Frames are rendered from the saved simulator states (neither the episodes nor
the attempts keep images), so nothing is simulated.

Writes figures/<split>_<index>_t<step>.mp4 and tables/videos.csv (which attempt each video shows).
"""

import argparse
import gzip
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfimprove import task
from selfimprove.config import load_config
from selfimprove.runs import Run

FPS = 20  # the control frequency: videos play in real time
CONTEXT = 40  # steps shown before the rescue step


def _frames(env, states, cameras, size):
    sim = env.env.sim
    out = []
    for state in states:
        sim.set_state_from_flattened(np.asarray(state))
        sim.forward()
        out.append(np.concatenate([sim.render(camera_name=c, width=size, height=size)[::-1] for c in cameras], axis=0))
    return out


def _label(frame, text, color=(255, 255, 255), border=None):
    from PIL import Image, ImageDraw

    img = Image.fromarray(np.ascontiguousarray(frame))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, img.width, 14], fill=(0, 0, 0))
    draw.text((4, 2), text, fill=color)
    if border is not None:
        draw.rectangle([0, 0, img.width - 1, img.height - 1], outline=border, width=4)
    return np.asarray(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="runs of point_of_no_return.py, one per part")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--count", type=int, default=6)
    ap.add_argument("--position", default="recover", choices=("recover", "avoid", "restart"))
    ap.add_argument("--cameras", nargs="+", default=["agentview"])
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    runs = [Path(r) for r in args.runs]
    fcfg = yaml.safe_load((runs[0] / "config.yaml").read_text())
    cfg = load_config(fcfg["config"])
    chunk = fcfg["chunk"]
    tables = {
        name: pd.concat([pd.read_csv(r / "tables" / f"{name}.csv").assign(run=str(r)) for r in runs], ignore_index=True)
        for name in ("attempts", "points", "failures")
    }
    a = tables["attempts"]
    hits = a[(a.arm == "soe_one") & a.success].merge(
        tables["points"][["split", "index", "t", "position"]], on=["split", "index", "t"]
    )
    hits = hits[hits.position == args.position].merge(
        tables["failures"][["split", "index", "frontier"]], on=["split", "index"]
    )
    hits = hits.assign(mid=hits.frontier > 0).sort_values(
        ["mid", "index", "t", "k"], ascending=[False, True, True, True]
    )
    chosen = hits.drop_duplicates(["split", "index"]).head(args.count)

    run = Run(
        cfg["task"]["name"],
        "rescue_videos",
        args.tag,
        {
            "runs": [str(r) for r in runs],
            "count": args.count,
            "position": args.position,
            "cameras": args.cameras,
            "size": args.size,
            "context": CONTEXT,
        },
        debug=args.debug,
    )
    import imageio

    env = task.make_env(cfg["task"]["dataset"], cfg["policy"]["obs"], absolute=True, images=False, offscreen=True)
    rows = []
    for c in chosen.itertuples():
        with open(Path(fcfg["rollouts_run"]) / "data" / "episodes" / c.split / f"{c.index:04d}.pkl", "rb") as f:
            ep = pickle.load(f)["episode"]
        with gzip.open(
            Path(c.run) / "data" / "successes" / f"{c.split}_{c.index:04d}" / f"t{c.t:03d}_soe_one_k{c.k}.pkl.gz"
        ) as f:
            rescue = pickle.load(f)
        assert rescue["start_step"] == c.t and np.array_equal(rescue["states"][0], ep.segment.states[c.t])
        task.load_scene(env, ep.model_xml, ep.segment.states[0])
        first = max(c.t - CONTEXT, 0)
        left = _frames(env, ep.segment.states[first:], args.cameras, args.size)
        right = _frames(env, list(ep.segment.states[first : c.t]) + list(rescue["states"]), args.cameras, args.size)
        n = max(len(left), len(right))
        frames = []
        for i in range(n):
            step = first + i
            alone = _label(
                left[min(i, len(left) - 1)], f"policy alone (failed)  step {min(step, first + len(left) - 1)}"
            )
            in_chunk = c.t <= step < c.t + chunk
            rescued = _label(
                right[min(i, len(right) - 1)],
                f"rescued  step {min(step, first + len(right) - 1)}" + ("  [perturbed chunk]" if in_chunk else ""),
                color=(255, 80, 80) if in_chunk else (255, 255, 255),
                border=(255, 0, 0) if in_chunk else None,
            )
            frames.append(np.concatenate([alone, rescued], axis=1))
        name = f"{c.split}_{c.index:04d}_t{c.t:03d}"
        path = run.dir / "figures" / f"{name}.mp4"
        imageio.mimsave(path, frames, fps=FPS)
        rows.append(
            {
                "video": path.name,
                "split": c.split,
                "index": c.index,
                "frontier": c.frontier,
                "t": c.t,
                "attempt": c.k,
                "original_length": len(ep.segment.actions),
                "rescued_length": c.t + len(rescue["actions"]),
            }
        )
        print(
            f"{name}: frontier {c.frontier}, rescued from step {c.t}, succeeded at step {c.t + len(rescue['actions'])}",
            flush=True,
        )
    run.save_table("videos", pd.DataFrame(rows))
    print(f"saved to {run.dir}")


if __name__ == "__main__":
    main()
