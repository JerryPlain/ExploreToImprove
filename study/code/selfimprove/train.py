"""Training data and training loop, in two settings: SOE's and Diffusion Policy's.

A trajectory is (observations by key, absolute actions), from the demonstrations or from successful
retries of failed episodes (scripts/rerun_failures.py). In SOE's setting each step t but the last gives
one sample: the observation at t and the training targets of the actions t+1 ... t+H (actions.py,
``chunk_indices`` and ``to_targets``). The samples are kept in host memory, images as uint8, and each
batch is copied to the GPU, where its images become floats in [0, 1]: a `Transport` policy with images
fills a 48 GB card almost by itself, and the samples grow with every round of practice.

SOE's setting: AdamW, a cosine schedule after 2000 warm-up iterations, samples drawn without
replacement until all are used, the policy and its exploration path trained at once
(``DiffusionPolicy.backward``), the final weights kept.

Diffusion Policy's setting, which UF-OPS and the later questions of the study use: a policy with an
observation history (each sample then also holds the earlier frames, copies of the first at a
trajectory's start), another warm-up, and a moving average of the weights, which is what is kept; its
windows and targets (``Samples``), its epochs (``Order``) and its held-out demonstrations
(``validation_mask``). These parts follow common/sampler.py and model/diffusion/ema_model.py of
Diffusion Policy (https://github.com/real-stanford/diffusion_policy, MIT, see THIRD_PARTY.md).

For learning from the good parts of failures, a trajectory may carry a label per step (GOOD or BAD,
diffusion_policy.py), the label of the segment the step lies in (``labelled_episodes``); trajectories
without labels (the demonstrations) count as GOOD.
"""

import copy
import pickle
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from diffusers.optimization import get_cosine_schedule_with_warmup

from selfimprove import actions as A
from selfimprove.diffusion_policy import GOOD

WARMUP = 2000  # iterations, SOE's setting


def demonstrations(dataset_path, filter_key, keys):
    """The demonstrations of ``filter_key`` (None: all) as trajectories (observations of ``keys``,
    actions)."""
    with h5py.File(dataset_path, "r") as f:
        if filter_key is None:
            names = sorted(f["data"].keys(), key=lambda n: int(n.split("_")[1]))
        else:
            names = [d.decode() for d in f["mask"][filter_key][()]]
        return [({k: f[f"data/{n}/obs/{k}"][()] for k in keys}, f[f"data/{n}/actions"][()]) for n in names]


def validation_mask(n, ratio, seed):
    """The demonstrations Diffusion Policy holds out for validation (its ``get_val_mask``): round(n * ratio)
    of them, at least one, drawn with NumPy's generator."""
    mask = np.zeros(n, dtype=bool)
    if ratio <= 0:
        return mask
    count = min(max(1, round(n * ratio)), n - 1)
    mask[np.random.default_rng(seed=seed).choice(n, size=count, replace=False)] = True
    return mask


def successful_reruns(run_dirs, keys):
    """The successful retries of scripts/rerun_failures.py runs as trajectories; the failed ones are not
    learned from, as in SOE. Images are recorded as the datasets store them."""
    out = []
    for run in map(Path, run_dirs):
        table = pd.read_csv(run / "tables" / "reruns.csv")
        for row in table[table.success].itertuples():
            with open(run / "data" / "episodes" / f"{row.index:04d}_t{row.attempt:d}.pkl", "rb") as f:
                seg = pickle.load(f)["episode"].segment
            out.append(({k: np.stack([o[k] for o in seg.obs]) for k in keys}, np.stack(seg.actions)))
    return out


def labelled_episodes(run_dirs, keys):
    """The episodes of scripts/label_segments.py runs, successful or not, as trajectories with a label
    per step."""
    out = []
    for run in map(Path, run_dirs):
        with open(run / "data" / "labels.pkl", "rb") as f:
            labelled = pickle.load(f)
        for item in labelled:
            with open(item["episode"], "rb") as f:
                seg = pickle.load(f)["episode"].segment
            if len(item["labels"]) != len(seg.actions):
                raise ValueError(f"{item['episode']}: {len(item['labels'])} labels for {len(seg.actions)} steps")
            obs = {k: np.stack([o[k] for o in seg.obs]) for k in keys}
            out.append((obs, np.stack(seg.actions), np.asarray(item["labels"])))
    return out


class Samples:
    """All training samples of a list of trajectories, in host memory; batches go to ``device``.

    ``convention`` "soe" pairs the observation at t with the actions t+1 ... t+H as offsets from the
    end effector, for every step but the last; "diffusion_policy" takes Diffusion Policy's windows,
    the actions from the first observation step on, absolute, for the steps its sampler gives with
    ``execute`` actions played per chunk (actions.py).

    A trajectory (obs, actions, labels) gives every sample the label of its step; ``labels`` is then a
    tensor over all samples, the unlabelled trajectories' GOOD, and None when no trajectory has labels.
    """

    def __init__(
        self, trajectories, obs_meta, horizon, lo, hi, arms, device, obs_steps=1, convention="soe", execute=None
    ):
        if convention not in ("soe", "diffusion_policy"):
            raise ValueError(f"unknown convention {convention!r}")
        self.rgb = [k for k, m in obs_meta.items() if m["type"] == "rgb"]
        self.low = [k for k, m in obs_meta.items() if m["type"] == "low_dim"]
        frames = {k: [] for k in obs_meta}
        targets, history, labels, offset = [], [], [], 0
        labelled = any(len(tr) == 3 for tr in trajectories)
        for obs, acts, *rest in trajectories:
            eef = np.stack([obs[f"robot{i}_eef_pos"] for i in range(arms)], axis=1)
            if convention == "soe":
                steps = len(acts) - 1
                for t in range(steps):
                    targets.append(A.to_targets(acts[A.chunk_indices(len(acts), t, horizon)], eef[t], lo, hi))
            else:
                steps = A.window_count(len(acts), horizon, obs_steps, execute)
                assert 0 < steps <= len(acts)
                for t in range(steps):
                    targets.append(A.normalize(acts[A.window_indices(len(acts), t, horizon, obs_steps)], lo, hi))
            # frames t - obs_steps + 1 ... t of this trajectory, the first repeated before its start
            history += [[offset + max(0, t - j) for j in range(obs_steps - 1, -1, -1)] for t in range(steps)]
            for k in obs_meta:
                frames[k].append(obs[k][:steps])
            labels.append(np.asarray(rest[0][:steps]) if rest else np.full(steps, GOOD))
            offset += steps
        self.history = torch.as_tensor(history, dtype=torch.long)  # sample -> its frames
        self.trajectories = len(trajectories)
        self.device = device
        self.obs = {k: torch.as_tensor(np.concatenate(frames[k])).float() for k in self.low}
        for k in self.rgb:  # (N, H, W, 3) uint8 -> (N, 3, H, W) uint8
            self.obs[k] = torch.as_tensor(np.concatenate(frames[k])).permute(0, 3, 1, 2).contiguous()
        self.targets = torch.as_tensor(np.stack(targets), dtype=torch.float32)
        self.labels = torch.as_tensor(np.concatenate(labels), dtype=torch.long) if labelled else None

    def __len__(self):
        return len(self.targets)

    def batch(self, idx):
        """The samples ``idx`` (a CPU index tensor) on the device; with an observation history the
        observations are (B, obs_steps, ...)."""
        frames = idx if self.history.shape[1] == 1 else self.history[idx]
        obs = {k: self.obs[k][frames].to(self.device).float() / 255.0 for k in self.rgb}
        obs.update({k: self.obs[k][frames].to(self.device) for k in self.low})
        return obs, self.targets[idx].to(self.device)


class Order:
    """Sample indices without replacement until every sample is used, then again.

    ``by_epoch`` (Diffusion Policy's shuffled DataLoader): batches never cross an epoch, so an
    epoch's last batch has the samples left over."""

    def __init__(self, n, generator, by_epoch=False):
        self.n, self.generator, self.queue = n, generator, torch.empty(0, dtype=torch.long)
        self.by_epoch = by_epoch

    def take(self, size):
        if self.by_epoch:
            if not len(self.queue):
                self.queue = torch.randperm(self.n, generator=self.generator)
            idx, self.queue = self.queue[:size], self.queue[size:]
            return idx
        while len(self.queue) < size:
            self.queue = torch.cat([self.queue, torch.randperm(self.n, generator=self.generator)])
        idx, self.queue = self.queue[:size], self.queue[size:]
        return idx


class EMA:
    """Diffusion Policy's EMAModel (update_after_step 0, inv_gamma 1, power 0.75, max 0.9999): a
    moving average of the weights whose decay grows with the number of updates."""

    def __init__(self, model, power=0.75, max_value=0.9999):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.power, self.max_value, self.updates = power, max_value, 0

    def update(self, model):
        """One update after an optimizer step; decay 0 for the first two, as DP's get_decay(0) and (1)."""
        step = self.updates - 1
        self.last_decay = 0.0 if step <= 0 else min(self.max_value, max(0.0, 1 - (1 + step) ** -self.power))
        self.updates += 1
        self._average(model, self.last_decay)

    @torch.no_grad()
    def _average(self, model, d):
        for avg, p in zip(self.model.parameters(), model.parameters()):
            avg.mul_(d).add_(p.detach(), alpha=1 - d)
        for avg, b in zip(self.model.buffers(), model.buffers()):
            avg.copy_(b)


def train(
    model,
    samples,
    iterations,
    batch_size,
    lr,
    weight_decay,
    seed,
    betas=(0.95, 0.999),
    log_every=100,
    save_every=None,
    save=None,
    warmup=WARMUP,
    ema=False,
    state=None,
    deadline=None,
    by_epoch=False,
):
    """Train ``model`` in place; one log row per ``log_every`` iterations (mean losses, training time
    so far).

    ``save(model, iteration)`` is called every ``save_every`` iterations and at the end. With ``ema``
    the moving average is what is saved, and at the end ``model`` takes its weights. ``by_epoch``:
    see ``Order``.

    ``state`` (a path) makes the training resumable, for machines that limit how long a job may run (the
    `Transport` policy of 300 demonstrations took about 34 hours): everything the remaining iterations
    depend on (weights, moving average, optimizer, schedule, sample order, random number generators, the
    log so far) is written there with every save and when the training stops after ``deadline`` (a
    ``time.time()`` value). A training that finds the file continues from it, with the same result as
    without the stop. The file is removed when all iterations are done, so it exists exactly while the
    training is unfinished.
    """
    if deadline is not None and state is None:
        raise ValueError("stopping at a deadline needs a state to continue from")
    order = Order(len(samples), torch.Generator().manual_seed(seed), by_epoch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=tuple(betas), weight_decay=weight_decay)
    schedule = get_cosine_schedule_with_warmup(optimizer, warmup, iterations)
    average = EMA(model) if ema else None
    log, totals, first, before = [], {}, 1, 0.0
    if state is not None and Path(state).exists():
        log, totals, first, before = _load_state(state, model, optimizer, schedule, order, average)
    model.train()
    start = time.time()
    for it in range(first, iterations + 1):
        idx = order.take(batch_size)
        obs, targets = samples.batch(idx)
        if samples.labels is None:
            losses = model.losses(obs, targets)
        else:
            losses = model.losses(obs, targets, samples.labels[idx].to(samples.device))
        model.backward(losses)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        schedule.step()
        if average is not None:
            average.update(model)
        for k, v in losses.items():
            totals[k] = totals.get(k, 0.0) + float(v)
        if it % log_every == 0:
            log.append(
                {
                    "iteration": it,
                    "lr": schedule.get_last_lr()[0],
                    "seconds": round(before + time.time() - start, 1),
                    **{k: v / log_every for k, v in totals.items()},
                }
            )
            totals = {}
        if save is not None and (it == iterations or (save_every and it % save_every == 0)):
            save(model if average is None else average.model, it)
        stop = deadline is not None and time.time() > deadline and it < iterations
        if state is not None and it < iterations and (stop or (save_every and it % save_every == 0)):
            _save_state(
                state, it, before + time.time() - start, log, totals, model, optimizer, schedule, order, average
            )
        if stop:
            return log
    if state is not None and Path(state).exists():
        Path(state).unlink()
    if average is not None:
        model.load_state_dict(average.model.state_dict())
    model.eval()
    return log


def _save_state(path, iteration, seconds, log, totals, model, optimizer, schedule, order, average):
    """Everything the iterations after ``iteration`` depend on. Written to a temporary file first: a
    training killed while writing leaves the previous state intact."""
    state = {
        "iteration": iteration,
        "seconds": seconds,
        "log": log,
        "totals": totals,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "schedule": schedule.state_dict(),
        "order_queue": order.queue,
        "order_generator": order.generator.get_state(),
        "rng_cpu": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "average": None if average is None else (average.model.state_dict(), average.updates),
    }
    tmp = Path(str(path) + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def _load_state(path, model, optimizer, schedule, order, average):
    """Restore what ``_save_state`` wrote; returns the log, the running loss totals, the next
    iteration and the training time so far."""
    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    schedule.load_state_dict(state["schedule"])
    order.queue = state["order_queue"]
    order.generator.set_state(state["order_generator"])
    if (average is None) != (state["average"] is None):
        raise ValueError("the saved training and this one differ in the moving average")
    if average is not None:
        average.model.load_state_dict(state["average"][0])
        average.updates = state["average"][1]
    torch.set_rng_state(state["rng_cpu"])
    if state["rng_cuda"] is not None:
        torch.cuda.set_rng_state_all(state["rng_cuda"])
    return state["log"], state["totals"], state["iteration"] + 1, state["seconds"]
