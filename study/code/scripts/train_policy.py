"""Train a policy on demonstrations and on the successful retries of failures.

    python scripts/train_policy.py --config square_lowdim --kind dp --seed 233 --tag pi0_s233
    python scripts/train_policy.py --config square_lowdim --kind dp --seed 233 --reruns <reruns runs> --tag pi1_s233
    python scripts/train_policy.py --config square_image_20 --kind soe --seed 233 --iterations 300 --tag speed --debug

``--kind`` is the model: ``dp`` is the plain diffusion policy (used by the methods DP and SIME), ``soe``
has SOE's exploration path beside it. Round 0 trains on the demonstrations; a later round adds the
successful retries of every earlier round (``--reruns``) and trains from scratch with the same seed, as
SOE does. Settings come from the config's ``train`` section (``--iterations`` overrides it, e.g. to
measure speed; ``epochs`` in the config instead of ``iterations`` gives passes over the samples). The
seed sets the initial weights and the order of the samples. Optional ``train`` keys: ``warmup``
iterations, ``ema``, ``val_ratio`` and ``val_seed`` (Diffusion Policy's held-out demonstrations, never
trained on); a config in ``epochs`` draws its batches epoch by epoch, as Diffusion Policy's DataLoader. A
policy with ``convention: diffusion_policy`` is trained on Diffusion Policy's windows
(selfimprove/train.py).

Writes the final weights to data/ckpt/last.pt (also written every ``save_every`` iterations), the
training log, and the loss curve. ``--keep-every N`` (a config in ``epochs``) also keeps the weights
after every N epochs, data/ckpt/epoch_XXXX.pt, the moving average as last.pt holds it: to measure how
different a policy's plans are after fewer epochs.

A long training can run in several parts: ``--hours`` stops it after that long and keeps its state
(data/ckpt/state.pt, removed when the training is done); the same command with ``--resume`` continues
the run with that tag, as if it had not stopped. It refuses if the settings or the training code
(selfimprove/, this script) differ from the run's start, which it checks with git.

``--init`` trains on from a saved policy instead of from scratch: the network starts from its weights
(policy.init_model: it must have been built with this config's ``policy`` section, normalization
included), with a new optimizer, learning-rate schedule and moving average. The config's ``finetune``
section, if it has one, replaces those keys of ``train`` (e.g. a lower ``lr``, fewer ``epochs``); the
settings used are in the run's config.yaml. The seed then sets only the order of the samples and the
training noise. The study trained every policy from scratch.

``--demonstrations`` trains on one of robomimic's subsets (a filter key such as ``50_percent`` or
``20_percent``) instead of the config's. Normalization stays the config's (the range of all
demonstrations), so policies trained on different subsets see the same action and observation scales.

``--labelled`` adds the episodes of scripts/label_segments.py runs, successful or not, every step with
its segment's label, and trains an advantage-conditioned policy: the config's ``advantage`` section
(``indicator_dim``, ``p_unknown``) joins the ``policy`` settings (selfimprove/diffusion_policy.py); the
demonstrations count as good.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfimprove import actions as A
from selfimprove import policy as P
from selfimprove.config import load_config
from selfimprove.diffusion_policy import GOOD
from selfimprove.provenance import changed_since
from selfimprove.runs import DEBUG_RUNS_ROOT, RUNS_ROOT, Run, find_run
from selfimprove.train import (
    WARMUP,
    Samples,
    demonstrations,
    labelled_episodes,
    successful_reruns,
    train,
    validation_mask,
)

TRAINING_CODE = ["selfimprove", "scripts/train_policy.py"]  # what a continued training must find unchanged


def plot_loss(path, log):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for k in [c for c in log.columns if c not in ("iteration", "lr", "seconds")]:
        ax.plot(log.iteration, log[k], label=k)
    ax.set_xlabel("iteration")
    ax.set_yscale("log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--kind", choices=("soe", "dp"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--reruns", nargs="*", default=[], help="scripts/rerun_failures.py runs whose successes to add")
    ap.add_argument(
        "--labelled", nargs="*", default=[], help="scripts/label_segments.py runs: train advantage-conditioned"
    )
    ap.add_argument(
        "--init", help="policy to train on from (data/ckpt/last.pt of a base_policy run); default: from scratch"
    )
    ap.add_argument("--demonstrations", help="robomimic filter key, e.g. 50_percent (default: the config's)")
    ap.add_argument("--iterations", type=int, help="override the config (speed tests)")
    ap.add_argument("--keep-every", type=int, help="also keep the weights every this many epochs")
    ap.add_argument("--hours", type=float, help="stop after this many hours, keeping the state for --resume")
    ap.add_argument("--resume", action="store_true", help="continue the unfinished run with this tag")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    deadline = time.time() + 3600 * args.hours if args.hours else None
    if args.hours and not args.resume and changed_since("HEAD", TRAINING_CODE):
        raise SystemExit("commit the training code first: --resume checks it against the commit the run started with")

    cfg = load_config(args.config)
    if args.demonstrations:
        cfg["task"]["demonstrations"] = args.demonstrations
    tc = dict(cfg["train"])
    if args.init:
        tc.update(cfg.get("finetune", {}))
    if args.iterations:
        tc["iterations"] = args.iterations
    pc = dict(cfg["policy"])
    pc["latent_dim"] = pc["latent_dim"] if args.kind == "soe" else 0
    if args.labelled:
        pc.update(cfg["advantage"])
    device = torch.device(cfg["device"])
    P.make_deterministic()
    settings = {
        "config": args.config,
        "kind": args.kind,
        "seed": args.seed,
        "train": tc,
        "policy": pc,
        "dataset": cfg["task"]["dataset"],
        "demonstrations": cfg["task"]["demonstrations"],
        "reruns": [str(Path(r).resolve()) for r in args.reruns],
    }
    if args.labelled:
        settings["labelled"] = [str(Path(r).resolve()) for r in args.labelled]
    if args.init:
        settings["init"] = str(Path(args.init).resolve())
    if args.keep_every:
        settings["keep_every_epochs"] = args.keep_every
    if args.resume:
        run_dir = find_run(
            (DEBUG_RUNS_ROOT if args.debug else RUNS_ROOT) / cfg["task"]["name"] / "base_policy", args.tag
        )
        if not (run_dir / "data" / "ckpt" / "state.pt").exists():
            if (run_dir / "metrics.json").exists():
                print(f"{run_dir} is already done")
                return
            raise SystemExit(f"{run_dir} has no state to continue from")
        if yaml.safe_load((run_dir / "config.yaml").read_text()) != yaml.safe_load(
            yaml.safe_dump(settings, sort_keys=False)
        ):
            raise SystemExit(f"the settings differ from those {run_dir} started with")
        commit = json.loads((run_dir / "manifest.json").read_text())["commit"]
        if changed_since(commit, TRAINING_CODE):
            raise SystemExit(f"the training code differs from commit {commit}, which {run_dir} started with")
        run = Run.reopen(run_dir)
    else:
        run = Run(
            cfg["task"]["name"],
            "base_policy",
            args.tag,
            settings,
            inputs=[cfg["task"]["dataset"]] + ([args.init] if args.init else []),
            debug=args.debug,
        )
    ckpt = run.data / "ckpt"
    ckpt.mkdir(exist_ok=True)

    torch.manual_seed(args.seed)  # before the model is built: the seed also gives its weights
    model = P.init_model(args.init, pc, device) if args.init else P.build_model(pc).to(device)
    arms = cfg["task"]["arms"]
    lo, hi = A.bounds(pc["position_min"], pc["position_max"], arms)
    keys = list(pc["obs"]) + [f"robot{i}_eef_pos" for i in range(arms) if f"robot{i}_eef_pos" not in pc["obs"]]
    demos = demonstrations(cfg["task"]["dataset"], cfg["task"]["demonstrations"], keys)
    held_out = np.flatnonzero(validation_mask(len(demos), tc.get("val_ratio", 0.0), tc.get("val_seed", 0)))
    demos = [d for i, d in enumerate(demos) if i not in set(held_out)]
    reruns = successful_reruns(args.reruns, keys)
    labelled = labelled_episodes(args.labelled, keys)
    samples = Samples(
        demos + reruns + labelled,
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
    per_epoch = -(-len(samples) // tc["batch_size"])
    if "epochs" in tc and not args.iterations:
        tc["iterations"] = tc["epochs"] * per_epoch
    keep = None
    if args.keep_every:
        if "epochs" not in tc or args.iterations:
            raise SystemExit("--keep-every needs a training length in epochs")
        keep = args.keep_every * per_epoch
        tc["save_every"] = keep  # save is called at every kept epoch (and at the end)
    if labelled:
        good = float((samples.labels == GOOD).float().mean())
        print(f"{len(labelled)} labelled episodes, {100 * good:.1f} % of all samples good", flush=True)
    print(
        f"{len(demos)} demonstrations, {len(reruns)} successful reruns, {len(samples)} samples, "
        f"{tc['iterations']} iterations",
        flush=True,
    )

    def save(m, it):
        P.save_checkpoint(ckpt / "last.pt", m, pc)
        if keep and it % keep == 0:
            P.save_checkpoint(ckpt / f"epoch_{it // per_epoch:04d}.pt", m, pc)

    state = ckpt / "state.pt" if args.hours or args.resume else None
    log = pd.DataFrame(
        train(
            model,
            samples,
            tc["iterations"],
            tc["batch_size"],
            tc["lr"],
            tc["weight_decay"],
            args.seed,
            betas=tc["betas"],
            log_every=min(100, tc["iterations"]),
            save_every=tc["save_every"],
            save=save,
            warmup=tc.get("warmup", WARMUP),
            ema=tc.get("ema", False),
            by_epoch="epochs" in tc,
            state=state,
            deadline=deadline,
        )
    )
    run.save_table("train_log", log)
    plot_loss(run.figure("loss"), log)
    if state is not None and state.exists():
        print(
            f"stopped after iteration {torch.load(state, map_location='cpu')['iteration']} of {tc['iterations']}; "
            f"continue with the same command and --resume"
        )
        return
    seconds = log.iloc[-1]["seconds"]  # training time over all parts, to the last logged iteration
    per_it = seconds / log.iloc[-1]["iteration"]
    run.save_metrics(
        {
            "demonstrations": len(demos),
            "held_out": held_out.tolist(),
            "reruns": len(reruns),
            "samples": len(samples),
            "labelled": len(labelled),
            "iterations": tc["iterations"],
            "final": log.iloc[-1].to_dict(),
            "wall_seconds": seconds,
            "seconds_per_iteration": per_it,
            "hours": seconds / 3600,
            "gpu_memory_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None,
        }
    )
    print(f"{per_it:.3f} s per iteration ({seconds / 3600:.2f} h); final {log.iloc[-1].to_dict()}")
    print(f"saved to {run.dir}")


if __name__ == "__main__":
    main()
