"""How different are a policy's plans (chunks) at one state? If they are all alike, there is nothing to pick.

    python scripts/plan_spread.py --config transport_image_300 --checkpoint <base_policy run>/data/ckpt/last.pt \
        --demos 26 129 130 194 229 257 --tag base_300_demonstrations
    python scripts/plan_spread.py --config square_lowdim --checkpoint <ckpt> --kinds own --every 16 \
        --demos 0 1 2 3 --tag pi0

Nothing runs in the simulator: the states are those of demonstrations the policy was not trained on. At
every ``--every``-th step of each demonstration, the policy sees that step's observation (and the one
before, for a two-frame policy) and draws ``--count`` plans in one batch, in several ways (``--kinds``
keeps some of them):

    own          its own sampling: a new diffusion noise each
    soe          SOE's exploration with alpha = the config's soe_scale: a new latent noise eps and a new
                 diffusion noise each
    soe_eps      one eps for all, a new diffusion noise each: the spread the sampling adds around one
                 perturbed condition
    own_ddim, soe_ddim   the same with SOE's sampler (DDIM, 20 steps): the sampler only matters when the
                 policy acts, so the same weights can be sampled both ways

A plain policy, without the exploration path, has only ``own`` and ``own_ddim``. ``--scales`` measures
SOE's kinds at several alpha, in columns named ``soe_a<alpha>``: the study looked for the alpha that moves
the plans of its second policy as far as alpha = 2 moves those of SOE's. Every alpha uses the same draws,
so the spreads differ only by alpha.

Spread (where.dispersion): the standard deviation of the hand's target position across the plans,
averaged over the steps, the arms and x, y, z; over the played steps (``execute`` from the current step)
and over the whole chunk, as the median over states. Also the latent's sigma, and how far SOE moves the
condition: the norm of c~ - c relative to the norm of c. ``cond_recon`` is the same without noise, decoded at
mu: the path is trained only so that the denoiser still makes the demonstrated actions, not to give back
c. Writes tables/states.csv (one row per state) and metrics.json (medians).
"""

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfimprove import actions as A
from selfimprove import policy as P
from selfimprove.config import load_config
from selfimprove.runs import Run
from selfimprove.where import dispersion

KINDS = ("own", "soe", "soe_eps", "own_ddim", "soe_ddim")


def demo_steps(dataset, demo, keys, every, obs_steps):
    """(step, observation history, end-effector positions) at every ``every``-th step of a
    demonstration; images as the environment gives them (float CHW in [0, 1])."""
    with h5py.File(dataset, "r") as f:
        g = f[f"data/demo_{demo}/obs"]
        obs = {k: g[k][()] for k in keys}
    length = len(next(iter(obs.values())))
    out = []
    for t in range(obs_steps - 1, length - 1, every):
        frames = []
        for s in range(t - obs_steps + 1, t + 1):
            frames.append(
                {k: (v[s].transpose(2, 0, 1) / 255.0 if k.endswith("_image") else v[s]) for k, v in obs.items()}
            )
        out.append((t, frames))
    return out


def batch(frames, keys, count, device):
    """The model's input for ``count`` copies of one observation history: (count, obs_steps, ...),
    or (count, ...) for a one-frame policy."""

    def one(k):
        x = torch.as_tensor(np.stack([np.asarray(f[k]) for f in frames]), dtype=torch.float32, device=device)
        return x if len(frames) > 1 else x[0]

    return {k: one(k)[None].expand(count, *one(k).shape).contiguous() for k in keys}


def to_absolute(targets, pc, eef, lo, hi):
    """Absolute actions (count, horizon, action_dim) from the model's normalized targets."""
    if pc.get("convention", "soe") == "diffusion_policy":
        return A.unnormalize(targets.astype(np.float64), lo, hi)
    return np.stack([A.from_targets(t, eef, lo, hi) for t in targets])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--demos", type=int, nargs="+", required=True, help="demonstrations the policy was not trained on")
    ap.add_argument("--every", type=int, default=32)
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--scales", type=float, nargs="+", help="SOE's alpha (default: the config's soe_scale)")
    ap.add_argument("--kinds", nargs="+", choices=KINDS, default=list(KINDS))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = torch.device(cfg["device"])
    P.make_deterministic()
    model, pc = P.load_model(args.checkpoint, device)
    model.eval()  # centre crops, as when the policy acts
    if not model.latent_dim and any(k.startswith("soe") for k in args.kinds):
        raise SystemExit("this policy has no exploration path: use --kinds own (or own_ddim)")
    scales = args.scales or [cfg["explore"]["soe_scale"]]
    named = args.scales is not None
    run = Run(
        cfg["task"]["name"],
        "plan_spread",
        args.tag,
        {
            "config": args.config,
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "demos": args.demos,
            "every": args.every,
            "count": args.count,
            "soe_scales": scales,
            "kinds": args.kinds,
        },
        inputs=[args.checkpoint],
        debug=args.debug,
    )
    ddim = P.build_model(dict(pc, sampler="ddim", num_inference_steps=20)).to(device)
    ddim.load_state_dict(model.state_dict())
    ddim.eval()
    arms = pc["action_dim"] // A.ABS_ARM
    lo, hi = A.bounds(pc["position_min"], pc["position_max"], arms)
    first = model.obs_steps - 1 if pc.get("convention", "soe") == "diffusion_policy" else 0
    played = slice(first, first + pc.get("execute", 8))
    keys = list(pc["obs"])
    eef_keys = [f"robot{i}_eef_pos" for i in range(arms)]

    rows = []
    for demo in args.demos:
        for t, frames in demo_steps(
            cfg["task"]["dataset"], demo, sorted(set(keys + eef_keys)), args.every, model.obs_steps
        ):
            obs = batch(frames, keys, args.count, device)
            eef = np.stack([frames[-1][k] for k in eef_keys])
            row = {"demo": demo, "step": t}
            if model.latent_dim:  # a policy with SOE's exploration path
                with torch.no_grad():
                    torch.manual_seed(P.derive_seed((demo, t, len(KINDS)), 0))
                    cond = model.encode(obs)[:1]
                    mu, sigma = model.exploration.describe(cond)
                    row["sigma_mean"] = float(sigma.mean())
                    eps = torch.randn_like(mu)
                    for scale in scales:
                        moved = model.exploration.q(mu + sigma * eps * scale) - cond
                        row["cond_shift" + (f"_a{scale:g}" if named else "")] = float(moved.norm() / cond.norm())
                    row["cond_recon"] = float((model.exploration.q(mu) - cond).norm() / cond.norm())
            for i, kind in enumerate(KINDS):
                if kind not in args.kinds:
                    continue
                net = ddim if kind.endswith("_ddim") else model
                explore = "soe" if kind.startswith("soe") else None
                for scale in scales if explore else [None]:
                    torch.manual_seed(P.derive_seed((demo, t, i), 0))
                    given = (
                        torch.randn(1, model.latent_dim, device=device).expand(args.count, -1)
                        if kind == "soe_eps"
                        else None
                    )
                    targets = net.sample_actions(obs, explore, scale, given).cpu().numpy()
                    chunks = to_absolute(targets, pc, eef, lo, hi)
                    name = kind.replace("soe", f"soe_a{scale:g}", 1) if explore and named else kind
                    row[f"{name}_played_mm"] = 1000 * dispersion(chunks[:, played])[0]
                    row[f"{name}_chunk_mm"] = 1000 * dispersion(chunks)[0]
            rows.append(row)
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)

    table = pd.DataFrame(rows)
    run.save_table("states", table)
    metrics = {c: float(table[c].median()) for c in table.columns if c not in ("demo", "step")}
    metrics["states"] = len(table)
    run.save_metrics(metrics)
    print(pd.Series(metrics).round(3).to_string())
    print(f"saved to {run.dir}")


if __name__ == "__main__":
    main()
