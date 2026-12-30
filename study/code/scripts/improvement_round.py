"""One round of SOE's self-improvement loop for one training seed: the reproduction.

    python scripts/improvement_round.py --config square_image_20 --seed 233 --round 0 --splits runs/square/splits/<run>
    python scripts/improvement_round.py --config square_image_20 --seed 233 --round 1 --splits runs/square/splits/<run>

Round 0 trains two models on the demonstrations: ``soe``, the policy with SOE's exploration path, and
``dp``, the plain diffusion policy. Every later round runs three lineages, each with its own data:

    soe    the policy with the path;  retries explore with SOE's path
    sime   the plain policy;          retries explore with SIME's noise on the condition
    dp     the plain policy;          retries without exploration

Round r of a lineage: retry every failure of round r-1 on ``pool`` 5 times (scripts/rerun_failures.py);
train a new policy from scratch with the lineage's seed on the demonstrations and the successful
retries of rounds 1..r (scripts/train_policy.py; one training after another, because one can take 46 GB of
the GPU; ``--lineages`` splits a round over several machines); then run it once on every ``pool`` state
(SOE's own test, and the failures of the next round) and ``--repeats`` times on every held-out ``eval``
state (scripts/rollout.py). Run tags are ``r<round>_<lineage>_s<seed>``; round 0 has ``r0_soe_s<seed>``
and ``r0_dp_s<seed>``, from which the sime and dp lineages start.

``--dry-run`` does the same with 200 training iterations, the ``debug`` split for both evaluations and
every run in runs_debug/: a check before the real run. Every step writes its own log to runs/logs/
(runs_debug/logs/).

``--lineages`` runs a subset of the lineages (rounds >= 1). ``--soe-scale`` replaces the config's noise
scale of SOE's exploration in the retries of the ``soe`` lineage, whose runs are then tagged
``r<round>_soe_a<scale>_s<seed>`` (its later rounds continue from those).
"""

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selfimprove.config import ROOT, load_config
from selfimprove.runs import DEBUG_RUNS_ROOT, RUNS_ROOT, find_run

LINEAGES = {"soe": ("soe", "soe"), "sime": ("dp", "sime"), "dp": ("dp", "none")}  # model kind, exploration


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--splits", required=True, help="splits run with pool and eval (debug for --dry-run)")
    ap.add_argument("--repeats", type=int, default=3, help="episodes per eval state")
    ap.add_argument("--lineages", nargs="+", choices=tuple(LINEAGES), default=tuple(LINEAGES))
    ap.add_argument("--soe-scale", type=float, help="noise scale of the soe lineage's reruns (default: the config's)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.round == 0 and (args.soe_scale is not None or tuple(args.lineages) != tuple(LINEAGES)):
        raise SystemExit("--lineages and --soe-scale apply to rounds >= 1")

    task = load_config(args.config)["task"]["name"]
    runs = DEBUG_RUNS_ROOT if args.dry_run else RUNS_ROOT
    root = runs / task
    debug = ["--debug"] if args.dry_run else []
    pool, held_out, repeats = ("debug", "debug", "1") if args.dry_run else ("pool", "eval", str(args.repeats))
    r, s = args.round, args.seed
    logs = runs / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    def start(name, argv):
        log = open(logs / f"{task}_r{r}_s{s}.{name}.log", "w")
        print(f"{name}: python {' '.join(map(str, argv))}  > {log.name}", flush=True)
        return subprocess.Popen([sys.executable, *map(str, argv)], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)

    def wait(name, proc):
        if proc.wait():
            raise SystemExit(f"{name} failed")

    if r == 0:
        trainings = {k: [k, []] for k in ("soe", "dp")}
    else:
        trainings = {}
        for lineage in args.lineages:
            kind, explore = LINEAGES[lineage]
            scaled = args.soe_scale is not None and explore == "soe"
            name = f"{lineage}_a{args.soe_scale:g}" if scaled else lineage
            prev = f"r0_{kind}_s{s}" if r == 1 else f"r{r - 1}_{name}_s{s}"
            tag = f"r{r}_{name}_s{s}"
            failed = find_run(root / "base_policy", prev) / "data" / "ckpt" / "last.pt"
            argv = ["scripts/rerun_failures.py", "--config", args.config, "--checkpoint", failed]
            argv += ["--rollouts", find_run(root / "rollouts", prev), "--explore", explore, "--round", r, "--tag", tag]
            argv += (["--scale", str(args.soe_scale)] if scaled else []) + debug
            wait(f"reruns_{lineage}", start(f"reruns_{lineage}", argv))
            reruns = [find_run(root / "reruns", f"r{j}_{name}_s{s}") for j in range(1, r + 1)]
            trainings[name] = [kind, reruns]

    for name, (kind, reruns) in trainings.items():
        argv = ["scripts/train_policy.py", "--config", args.config, "--kind", kind, "--seed", s]
        argv += ["--tag", f"r{r}_{name}_s{s}", *(["--reruns", *reruns] if reruns else []), *debug]
        argv += ["--iterations", "200"] if args.dry_run else []
        wait(f"training {name}", start(f"train_{name}", argv))

    for name in trainings:
        tag = f"r{r}_{name}_s{s}"
        ckpt = find_run(root / "base_policy", tag) / "data" / "ckpt" / "last.pt"
        for split, extra in (
            (pool, ["--experiment", "rollouts"]),
            (held_out, ["--experiment", "eval", "--repeats", repeats]),
        ):
            argv = ["scripts/rollout.py", "--config", args.config, "--checkpoint", ckpt, "--splits", args.splits]
            argv += ["--split", split, *extra, "--tag", tag, *debug]
            wait(f"{split} of {tag}", start(f"{extra[1]}_{name}", argv))


if __name__ == "__main__":
    main()
