"""Running the diffusion policy chunk by chunk, with explicit and reproducible randomness.

All noise (diffusion sampling, SOE's latent noise, SIME's noise on the condition) comes from torch's
global random generator. The policy reseeds it every time it predicts a new action chunk, from a *seed
stream* and the episode step:

    seed = derive_seed(stream, step)

The same stream from the same state therefore gives the same actions: a branch that restores step
t and keeps the original stream reproduces the original episode exactly, and a branch with a
different stream gives a new sample. ``predict_many`` predicts for many episodes at once; there every
request has its own generator, seeded in the same way.
"""

import os

import numpy as np
import torch

from selfimprove import actions as A
from selfimprove.diffusion_policy import DiffusionPolicy


def derive_seed(stream, step):
    """Deterministic 32-bit seed from a seed stream (int or tuple of ints) and an episode step."""
    entropy = list(stream) if isinstance(stream, (tuple, list)) else [int(stream)]
    return int(np.random.SeedSequence(entropy + [int(step)]).generate_state(1, dtype=np.uint32)[0])


def make_deterministic():
    """Ask torch for deterministic kernels so that a fixed seed gives identical actions."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


class ChunkPolicy:
    """Executes a DiffusionPolicy one action at a time and keeps the queue of planned actions.

    Actions are absolute (actions.py): the policy's targets with the end-effector position of the step
    that predicted them added back and the normalization undone. ``execute``: how many actions of each
    predicted chunk are played before the next prediction; None plays the whole chunk (SOE's setting).
    A model with ``obs_steps`` > 1 is given the observations of the last ``obs_steps`` steps; at the
    start of an episode (or a branch) the missing earlier ones are copies of the first, as in
    Diffusion Policy. ``act`` records every observation; ``predict_chunk`` only reads the history.

    A policy trained with Diffusion Policy's convention (``convention: diffusion_policy`` in its
    config) predicts absolute targets from the first observation step on: the action of the current step
    is at position obs_steps - 1, where playing starts, and ``execute`` is the number its training
    windows were made for (the config's).
    """

    def __init__(self, model, policy_cfg, device):
        self.model = model.eval()
        self.device = device
        self.arms = policy_cfg["action_dim"] // A.ABS_ARM
        self.lo, self.hi = A.bounds(policy_cfg["position_min"], policy_cfg["position_max"], self.arms)
        self.absolute = policy_cfg.get("convention", "soe") == "diffusion_policy"
        self.first = model.obs_steps - 1 if self.absolute else 0  # chunk position of the current step
        self._trained_execute = policy_cfg.get("execute") if self.absolute else None
        self._queue = []
        self._history = []  # observations of the previous steps (obs_steps - 1 of them)
        self._execute = self._trained_execute
        self.last_seed = None
        self.last_eps = None  # SOE latent noise of the last predicted chunk, if it explored with SOE
        self.last_cond = None  # observation encoder's output for the last predicted chunk
        self.last_targets = None  # the last predicted chunk as the model gives it (normalized targets)

    @property
    def execute(self):
        return self._execute

    @execute.setter
    def execute(self, n):
        """None: the whole chunk (SOE's convention), or what the policy was trained for (Diffusion Policy's)."""
        if self.absolute and n not in (None, self._trained_execute):
            raise ValueError(f"this policy was trained to play {self._trained_execute} actions per chunk, not {n}")
        self._execute = self._trained_execute if self.absolute else n

    def _played(self, chunk):
        """The actions of a predicted chunk that are played: ``execute`` of them from the current step."""
        chunk = list(chunk)[self.first :]
        return chunk if self.execute is None else chunk[: self.execute]

    def reset(self):
        """Forget any planned actions and earlier observations, e.g. at the start of an episode."""
        self._queue = []
        self._history = []
        self.last_seed = None
        self.last_eps = None
        self.last_cond = None
        self.last_targets = None

    def remember(self, observations):
        """Take ``observations`` (as ``act`` takes them, oldest first) as what the earlier steps saw, e.g.
        before a saved state an episode is continued from; without them the first frame is repeated."""
        if self.model.obs_steps > 1:
            self._history = list(observations)[-(self.model.obs_steps - 1) :]

    def clear_queue(self):
        """Drop the remaining planned actions; the next call predicts a fresh chunk (hand-back)."""
        self._queue = []

    def queue_length(self):
        return len(self._queue)

    def queue_chunk(self, chunk, seed, eps, cond, targets):
        """Plan a chunk chosen elsewhere (verifier.Selector) as if this policy had just predicted
        it: the next ``act`` calls play it, and ``last_*`` describe it for the record."""
        self._queue = self._played(chunk)
        self.last_seed, self.last_eps, self.last_cond, self.last_targets = seed, eps, cond, targets

    def act(self, obs, step, stream, explore=None, scale=None, eps=None):
        """Absolute action for this step; predicts a new chunk if the queue is empty.

        ``explore``: None, "soe" or "sime" with noise scale ``scale``; ``eps``: a given SOE latent noise
        (DiffusionPolicy.sample_actions).
        """
        if not self._queue:
            self._queue = self._played(self.predict_chunk(obs, step, stream, explore, scale, eps))
        if self.model.obs_steps > 1:
            self._history = (self._history + [obs])[-(self.model.obs_steps - 1) :]
        return self._queue.pop(0)

    def _batch(self, obs):
        """The model's input for the current observation ``obs`` (with the history if it takes one)."""

        def tensor(x):
            return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.device)

        if self.model.obs_steps == 1:
            return {k: tensor(obs[k])[None] for k in self.model.obs_meta}
        frames = (self._history + [obs])[-self.model.obs_steps :]
        frames = [frames[0]] * (self.model.obs_steps - len(frames)) + frames
        return {k: tensor(np.stack([np.asarray(f[k]) for f in frames]))[None] for k in self.model.obs_meta}

    def predict_chunk(self, obs, step, stream, explore=None, scale=None, eps=None):
        self.last_seed = derive_seed(stream, step)
        torch.manual_seed(self.last_seed)
        targets = self.model.sample_actions(self._batch(obs), explore, scale, eps)[0].cpu().numpy()
        eps = self.model.last_eps
        self.last_eps = None if eps is None else eps[0].cpu().numpy()
        self.last_cond = self.model.last_cond[0].cpu().numpy()
        self.last_targets = targets
        return self.absolute_chunk(targets, obs)

    def absolute_chunk(self, targets, obs):
        """Absolute actions of a chunk of the model's normalized targets predicted at ``obs``."""
        if self.absolute:
            return A.unnormalize(np.array(targets, dtype=np.float64), self.lo, self.hi)
        eef = np.stack([np.asarray(obs[f"robot{i}_eef_pos"]) for i in range(self.arms)])
        return A.from_targets(targets, eef, self.lo, self.hi)


def predict_many(requests, slots, rows):
    """The chunks of many requests in one batch, so that one call serves many episodes and the several
    plans of each. A request is (policy, obs, step, stream, explore, scale), explore None or
    "soe"; requests of one policy share its observation. Each request draws from its own generator,
    seeded as ``ChunkPolicy.predict_chunk`` seeds it (derive_seed(stream, step)), so it gets the same
    chunk up to floating point (about 1e-6: batched arithmetic is not bit-identical to one row at a
    time). Observations are encoded ``slots`` at a time and chunks sampled ``rows`` at a time, padded,
    so the arithmetic of a call does not depend on how many requests it has. Returns, per request,
    (absolute chunk, seed, latent noise, condition, normalized targets) as ``ChunkPolicy.queue_chunk``
    takes them."""
    model = requests[0][0].model
    device = next(model.parameters()).device
    policies = list({id(r[0]): r[0] for r in requests}.values())
    if len(policies) > slots or len(requests) > rows:
        raise ValueError(f"{len(policies)} policies and {len(requests)} requests exceed {slots} slots and {rows} rows")
    first_obs = {id(r[0]): r[1] for r in reversed(requests)}
    inputs = [p._batch(first_obs[id(p)]) for p in policies]
    batch = {
        k: torch.cat([x[k] for x in inputs] + [torch.zeros_like(inputs[0][k])] * (slots - len(inputs)))
        for k in inputs[0]
    }
    with torch.no_grad():
        encoded = model.encode(batch)
    where = {id(p): i for i, p in enumerate(policies)}
    cond = torch.zeros(rows, encoded.shape[1], device=device)
    cond[: len(requests)] = encoded[[where[id(r[0])] for r in requests]]
    seeds = [derive_seed(r[3], r[2]) for r in requests]
    pad = rows - len(requests)
    generators = [torch.Generator(device=device).manual_seed(s) for s in seeds + [0] * pad]
    targets, eps = model.sample_rows(
        cond, [r[4] for r in requests] + [None] * pad, [r[5] for r in requests] + [None] * pad, generators
    )
    targets, out = targets.cpu().numpy(), []
    for i, (policy, obs, *_rest) in enumerate(requests):
        out.append(
            (
                policy.absolute_chunk(targets[i], obs),
                seeds[i],
                None if eps[i] is None else eps[i][0].cpu().numpy(),
                cond[i].cpu().numpy(),
                targets[i],
            )
        )
    return out


def build_model(policy_cfg, latent_dim=None):
    """The network of a ``policy`` config section; ``latent_dim`` overrides it (0: plain DP)."""
    if policy_cfg.get("convention", "soe") == "diffusion_policy" and not (
        policy_cfg.get("low_dim_bounds") and policy_cfg.get("execute")
    ):
        raise ValueError("Diffusion Policy's convention needs low_dim_bounds and execute")
    return DiffusionPolicy(
        obs_meta=policy_cfg["obs"],
        action_dim=policy_cfg["action_dim"],
        horizon=policy_cfg["chunk"],
        crop_shape=policy_cfg["crop"],
        image_features=policy_cfg["image_features"],
        down_dims=tuple(policy_cfg["down_dims"]),
        num_inference_steps=policy_cfg["num_inference_steps"],
        latent_dim=policy_cfg["latent_dim"] if latent_dim is None else latent_dim,
        latent_hidden_dim=policy_cfg["latent_hidden_dim"],
        kl_weight=policy_cfg["kl_weight"],
        obs_steps=policy_cfg.get("obs_steps", 1),
        sampler=policy_cfg.get("sampler", "ddim"),  # SOE's setting when absent
        step_embed_dim=policy_cfg.get("step_embed_dim", 256),
        low_dim_bounds=policy_cfg.get("low_dim_bounds"),
        indicator_dim=policy_cfg.get("indicator_dim", 0),
        p_unknown=policy_cfg.get("p_unknown", 0.0),
    )


def save_checkpoint(path, model, policy_cfg):
    """Save a policy with the config section it was built from."""
    torch.save({"state_dict": model.state_dict(), "policy": dict(policy_cfg), "latent_dim": model.latent_dim}, path)


def load_model(path, device=None):
    """The network saved by ``save_checkpoint``, and its config section."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(path, map_location=device)
    model = build_model(state["policy"], state["latent_dim"])
    model.load_state_dict(state["state_dict"], strict=True)
    return model.to(device), state["policy"]


def init_model(path, policy_cfg, device=None):
    """The network saved at ``path``, to train on from it instead of from scratch. It must have been
    built from ``policy_cfg``: the same network, and the same normalization bounds, without which its
    outputs would mean other actions than before."""
    model, saved = load_model(path, device)
    differ = sorted(k for k in set(saved) | set(policy_cfg) if saved.get(k) != policy_cfg.get(k))
    if differ:
        raise ValueError(f"{path} was built with other policy settings: {differ}")
    return model


def load_policy(path, device=None):
    """The policy saved at ``path``, ready to act chunk by chunk."""
    model, policy_cfg = load_model(path, device)
    return ChunkPolicy(model, policy_cfg, next(model.parameters()).device)
