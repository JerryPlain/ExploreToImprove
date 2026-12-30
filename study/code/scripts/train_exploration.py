"""Train a new exploration path (SOE's) for a finished policy, which stays as it is.

    python scripts/train_exploration.py --config transport_image_300 --checkpoint <base_policy run>/data/ckpt/last.pt \
        --hidden 512 --iterations 444150 --seed 233 --tag h512_s233

SOE trains the path together with the policy, but the path's losses never reach the policy
(selfimprove/explore.py), so it can as well be trained afterwards, on the final denoiser. Why again: the
path has hidden layers of 128. SOE's own policy describes a situation with 274 numbers, the one of
transport_image_300 with 4132. There the path's loss stopped improving early, and even without noise the
chunks made through it differ about three times as much from each other as the policy's own. Here a
fresh path with hidden layers of ``--hidden`` (the latent keeps its 16 numbers) is trained with SOE's
losses (``explored`` + KL weight x ``kl``) and the policy's training settings (the config's ``train``:
optimizer, schedule, moving average, order of the samples, the same held-out demonstrations), for
``--iterations`` iterations. ``--hidden 128`` is the control: the size as before, trained like the others.

Writes data/ckpt/last.pt, the policy with the new path (scripts/rerun_failures.py and
scripts/plan_spread.py take it like any policy); the training log; and metrics with the losses on the
held-out demonstrations, ``plain`` (the policy's own) and ``explored`` (through the path), for the old
path and the new one.
"""

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfimprove import actions as A
from selfimprove import policy as P
from selfimprove.config import load_config
from selfimprove.explore import ExplorationPath
from selfimprove.runs import Run
from selfimprove.train import WARMUP, Samples, demonstrations, train, validation_mask

VAL_SEED = 0  # the noise of the held-out losses, the same for every path


class PathAlone(nn.Module):
    """The exploration path as train.train expects a model: its parameters are the only ones (the
    optimizer and the moving average see nothing else), its losses are SOE's without the policy's own."""

    def __init__(self, policy):
        super().__init__()
        self.path = policy.exploration
        object.__setattr__(self, "policy", policy)  # not a submodule: frozen
        policy.requires_grad_(False)
        self.requires_grad_(True)

    def losses(self, obs, actions):
        with torch.no_grad():
            cond = self.policy.encode(obs)
        decoded, kl = self.path.training_sample(cond)
        explored = self.policy.denoising_loss(decoded, actions)
        return {"loss": explored + self.policy.kl_weight * kl, "explored": explored, "kl": kl}

    def backward(self, losses):
        losses["loss"].backward()

    def __deepcopy__(self, memo):
        """The moving average copies the path; the frozen policy is shared."""
        memo[id(self.policy)] = self.policy
        new = self.__class__.__new__(self.__class__)
        memo[id(self)] = new
        new.__dict__.update(copy.deepcopy(self.__dict__, memo))
        return new


@torch.no_grad()
def held_out_losses(model, samples, batch_size):
    """Mean ``plain`` and ``explored`` over the held-out samples (centre crops, fixed noise)."""
    model.eval()
    torch.manual_seed(VAL_SEED)
    totals, n = {"plain": 0.0, "explored": 0.0}, 0
    for idx in torch.arange(len(samples)).split(batch_size):
        obs, actions = samples.batch(idx)
        losses = model.losses(obs, actions)
        for k in totals:
            totals[k] += float(losses[k]) * len(idx)
        n += len(idx)
    return {k: v / n for k, v in totals.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True, help="the policy (with an exploration path) to keep as it is")
    ap.add_argument("--hidden", type=int, required=True, help="hidden width of the new path")
    ap.add_argument("--iterations", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tc = dict(cfg["train"])
    device = torch.device(cfg["device"])
    P.make_deterministic()
    policy, pc = P.load_model(args.checkpoint, device)
    if policy.latent_dim == 0:
        raise SystemExit("the policy has no exploration path")
    pc = dict(pc, latent_hidden_dim=args.hidden)
    run = Run(
        cfg["task"]["name"],
        "train_exploration",
        args.tag,
        {
            "config": args.config,
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "hidden": args.hidden,
            "iterations": args.iterations,
            "seed": args.seed,
            "train": tc,
            "dataset": cfg["task"]["dataset"],
        },
        inputs=[args.checkpoint, cfg["task"]["dataset"]],
        debug=args.debug,
    )

    arms = cfg["task"]["arms"]
    lo, hi = A.bounds(pc["position_min"], pc["position_max"], arms)
    keys = list(pc["obs"]) + [f"robot{i}_eef_pos" for i in range(arms) if f"robot{i}_eef_pos" not in pc["obs"]]
    demos = demonstrations(cfg["task"]["dataset"], cfg["task"]["demonstrations"], keys)
    held_out = set(
        np.flatnonzero(validation_mask(len(demos), tc.get("val_ratio", 0.0), tc.get("val_seed", 0))).tolist()
    )
    if not held_out:
        raise SystemExit("the config holds out no demonstrations to measure the path on")

    def samples(trajectories):
        return Samples(
            trajectories,
            pc["obs"],
            pc["chunk"],
            lo,
            hi,
            arms,
            device,
            obs_steps=pc.get("obs_steps", 1),
            convention=pc.get("convention", "soe"),
            execute=pc.get("execute"),
        )

    train_samples = samples([d for i, d in enumerate(demos) if i not in held_out])
    val_samples = samples([d for i, d in enumerate(demos) if i in held_out])
    before = held_out_losses(policy, val_samples, tc["batch_size"])
    print(f"{len(train_samples)} samples, {len(val_samples)} held out; old path: {before}", flush=True)

    torch.manual_seed(args.seed)  # the new path's initial weights
    cond_dim = policy.exploration.p[0].in_features
    policy.exploration = ExplorationPath(cond_dim, policy.latent_dim, args.hidden).to(device)
    policy.train()  # random crops, as when the path was first trained
    log = pd.DataFrame(
        train(
            PathAlone(policy),
            train_samples,
            args.iterations,
            tc["batch_size"],
            tc["lr"],
            tc["weight_decay"],
            args.seed,
            betas=tc["betas"],
            log_every=min(100, args.iterations),
            warmup=tc.get("warmup", WARMUP),
            ema=tc.get("ema", False),
            by_epoch="epochs" in tc,
        )
    )
    after = held_out_losses(policy, val_samples, tc["batch_size"])
    (run.data / "ckpt").mkdir()
    P.save_checkpoint(run.data / "ckpt" / "last.pt", policy, pc)
    run.save_table("train_log", log)
    seconds = log.iloc[-1]["seconds"]
    run.save_metrics(
        {
            "samples": len(train_samples),
            "held_out_samples": len(val_samples),
            "held_out": sorted(held_out),
            "parameters": sum(p.numel() for p in PathAlone(policy).parameters()),
            "held_out_old": before,
            "held_out_new": after,
            "final": log.iloc[-1].to_dict(),
            "seconds_per_iteration": seconds / log.iloc[-1]["iteration"],
            "hours": seconds / 3600,
            "gpu_memory_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None,
        }
    )
    print(f"held out: old path {before}, new {after}; {seconds / log.iloc[-1]['iteration']:.3f} s per iteration")
    print(f"saved to {run.dir}")


if __name__ == "__main__":
    main()
