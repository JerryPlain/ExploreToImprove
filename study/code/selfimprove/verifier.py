"""A learned verifier: a scorer trained on the policy's own episodes, and choosing chunks with it.

The scorer follows UF-OPS (Attarian et al., https://arxiv.org/abs/2603.10282, its classifier "C"): from
the state (the policy's frozen observation encoding), the candidate chunk (the model's normalized
targets, flattened) and the step (sinusoidal embedding), predict whether the episode ends in success.
Every chunk of an episode is labelled with that episode's outcome. Loss: cross-entropy plus a
contrastive term that pushes the penultimate features of successful and failed samples at least a margin
apart. Where the paper leaves a detail open, the choice made here is noted.

A Selector replaces the policy's next chunk by the best of N candidates: the policy's own samples
("plain", different diffusion noise) and SOE's exploration ("soe", a new latent noise each). The
same candidates can be chosen at random instead (an ablation), and CoinFlip collects the scorer's
training episodes: each chunk is the policy's own or SOE's with equal chance, so that whatever kind
a chunk is, the chunks after it are the same mix. Periodic explores every other chunk instead.

Seed streams: candidate j is (*stream, CANDIDATE + j), the random choice (*stream, PICK) and the
coin (*stream, COIN), each with the step appended (policy.derive_seed). The offsets are larger
than any step: NumPy pads seed lists of up to 4 numbers with zeros, so a small offset could equal
a step and give a candidate the seed of an ordinary chunk.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

from selfimprove.policy import derive_seed

MODES = {
    "plain10": ("plain",) * 10,
    "mixed": ("plain",) * 5 + ("soe",) * 5,
    "soe10": ("soe",) * 10,
    "mixed_random": ("plain",) * 5 + ("soe",) * 5,  # the same candidates as "mixed", chosen at random
}
CANDIDATE, PICK, COIN = 1000, 2000, 3000


# -- training samples -------------------------------------------------------------------------------


def segment_samples(segment):
    """Every chunk boundary of a recorded segment where the policy predicted a chunk: encoder output,
    normalized targets (flattened) and step, each labelled with the segment's outcome."""
    rows = [
        (c, np.asarray(tg).reshape(-1), segment.start_step + i)
        for i, (c, tg) in enumerate(zip(segment.cond, segment.targets))
        if c is not None
    ]
    cond, targets, steps = (np.stack(x) for x in zip(*rows))
    return cond, targets, steps, np.full(len(rows), float(segment.success))


def split_groups(groups, fraction, seed=0):
    """Validation mask: a ``fraction`` of the distinct ``groups`` (initial states), whole groups."""
    groups = np.asarray(groups)
    unique = np.random.default_rng(seed).permutation(np.unique(groups))
    val = set(unique[: max(1, int(round(fraction * len(unique))))])
    return np.array([g in val for g in groups])


# -- the scorer ---------------------------------------------------------------------------------------


def time_embedding(steps, dim):
    """Sinusoidal embedding of integer steps (n,) -> (n, dim)."""
    steps = torch.as_tensor(steps, dtype=torch.float32)
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=steps.device) / half)
    angles = steps[:, None] * freqs[None]
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)


def _sn(i, o):
    return torch.nn.utils.spectral_norm(torch.nn.Linear(i, o))


class Net(torch.nn.Module):
    """UF-OPS's classifier with the settings ``s`` (a config's ``scorer`` section). The observation
    (already standardized) through a LayerNorm and, in training, noise; observation and action each
    through an encoder (spectral-norm linear, LayerNorm, GELU, spectral-norm linear, LayerNorm); with
    the time embedding, a trunk of two blocks (spectral-norm linear, LayerNorm, activation, a dropout
    in between) and a head (dropout, linear). ``features``, the trunk's output before the head's
    dropout, is the embedding of the contrastive term. UF-OPS's low-dim settings (its Table VIII) have
    no spectral norm (``spectral_norm`` false), no LayerNorm in the encoders and ReLU in them
    (``encoder_activation``). Settings without these two keys mean spectral norm and GELU, as for images."""

    def __init__(self, obs_dim, act_dim, s):
        super().__init__()
        self.s = dict(s)
        activations = {"relu": torch.nn.ReLU, "gelu": torch.nn.GELU}
        enc, act_fn = s["encoder"], activations[s["trunk_activation"]]
        enc_fn = activations[s.get("encoder_activation", "gelu")]
        lin = _sn if s.get("spectral_norm", True) else torch.nn.Linear

        def encoder(i):
            if s["encoder_layernorm"]:
                return torch.nn.Sequential(
                    lin(i, enc), torch.nn.LayerNorm(enc), enc_fn(), lin(enc, enc), torch.nn.LayerNorm(enc)
                )
            return torch.nn.Sequential(lin(i, enc), enc_fn(), lin(enc, enc), enc_fn())

        if s["obs_layernorm"]:
            self.obs_norm = torch.nn.LayerNorm(obs_dim)
        self.obs, self.act = encoder(obs_dim), encoder(act_dim)
        h1, h2 = s["trunk"]
        self.block1 = torch.nn.Sequential(
            lin(2 * enc + s["time_embedding"], h1),
            torch.nn.LayerNorm(h1),
            act_fn(),
            torch.nn.Dropout(s["dropout_trunk"]),
        )
        self.block2 = torch.nn.Sequential(lin(h1, h2), torch.nn.LayerNorm(h2), act_fn())
        self.head = torch.nn.Sequential(torch.nn.Dropout(s["dropout_head"]), torch.nn.Linear(h2, 1))

    def features(self, obs, act, steps):
        if self.s["obs_layernorm"]:
            obs = self.obs_norm(obs)
        if self.training:
            obs = obs + self.s["obs_noise"] * torch.randn_like(obs)
        x = torch.cat(
            [self.obs(obs), self.act(act), time_embedding(steps, self.s["time_embedding"]).to(obs.device)], dim=1
        )
        return self.block2(self.block1(x))

    def forward(self, obs, act, steps):
        z = self.features(obs, act, steps)
        return self.head(z).squeeze(-1), z


def contrastive(z, y, rng, margin):
    """UF-OPS's auxiliary term: every successful sample is paired with a random failed one in the
    batch and vice versa (the pairing is not given in the paper: our choice), and pairs closer than
    the margin are penalized: mean of max(0, margin - |z+ - z-|)^2. Zero if the batch has one class."""
    pos, neg = torch.nonzero(y > 0.5).squeeze(-1), torch.nonzero(y < 0.5).squeeze(-1)
    if len(pos) == 0 or len(neg) == 0:
        return z.sum() * 0.0
    p = torch.cat([pos, pos[torch.as_tensor(rng.integers(len(pos), size=len(neg)), device=z.device)]])
    n = torch.cat([neg[torch.as_tensor(rng.integers(len(neg), size=len(pos)), device=z.device)], neg])
    return F.relu(margin - (z[p] - z[n]).norm(dim=1)).pow(2).mean()


class Scorer:
    """A trained Net with the standardization of its training observations (the actions stay in the
    policy's normalized space, as UF-OPS gives them)."""

    def __init__(self, net, stats, device):
        self.net, self.stats, self.device = net.eval(), stats, device

    def _inputs(self, cond, targets):
        s = self.stats
        obs = (np.asarray(cond) - s["obs_mean"]) / s["obs_std"]
        act = np.asarray(targets).reshape(len(obs), -1)
        return (
            torch.as_tensor(obs, dtype=torch.float32, device=self.device),
            torch.as_tensor(act, dtype=torch.float32, device=self.device),
        )

    @torch.no_grad()
    def score(self, cond, targets, steps):
        """Predicted success probability of each (state, chunk, step)."""
        obs, act = self._inputs(cond, targets)
        logit, _ = self.net(obs, act, torch.as_tensor(np.asarray(steps), device=self.device))
        return torch.sigmoid(logit).cpu().numpy()

    def save(self, path):
        torch.save({"state_dict": self.net.state_dict(), "stats": self.stats, "settings": self.net.s}, path)

    @staticmethod
    def load(path, device=None):
        """A saved scorer, with the settings it stores."""
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        blob = torch.load(path, map_location=device)
        s = blob["settings"]
        sd = blob["state_dict"]
        act_dim = int(sd["act.0.weight_orig" if "act.0.weight_orig" in sd else "act.0.weight"].shape[1])
        net = Net(len(blob["stats"]["obs_mean"]), act_dim, s).to(device)
        net.load_state_dict(blob["state_dict"])
        return Scorer(net, blob["stats"], device)


def _column_stats(x, rows, chunk=100000):
    """Mean and standard deviation (+ 1e-6) of each column of ``x`` over the rows marked in ``rows``,
    accumulated in float64 a chunk at a time, without copying the rows."""
    total = torch.zeros(x.shape[1], dtype=torch.float64, device=x.device)
    squares, n = torch.zeros_like(total), 0
    for i in range(0, len(x), chunk):
        part = x[i : i + chunk][rows[i : i + chunk]].double()
        total += part.sum(0)
        squares += (part * part).sum(0)
        n += len(part)
    mean = total / n
    std = (squares / n - mean * mean).clamp(min=0).sqrt()
    return mean.float(), std.float() + 1e-6


def train(cond, targets, steps, y, groups, s, epochs=None, seed=0):
    """Train UF-OPS's classifier with the settings ``s`` (a config's ``scorer`` section; ``epochs``
    overrides theirs, for trying things out) on all samples of the training groups: AdamW, the learning rate
    decayed linearly to ``lr_end`` of it, and the epoch with the lowest validation cross-entropy kept
    (UF-OPS: 80/20 split by trajectory; here by initial state, so that all episodes of one initial
    state stay on the same side). Returns (Scorer, history)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    epochs = epochs or s["epochs"]
    val = split_groups(groups, s["val_fraction"], seed=seed)
    tr = ~val
    # a copy on the device, standardized there in place: the states of 12,000 `Transport` episodes take about 15 GB
    obs = torch.tensor(cond, dtype=torch.float32, device=device)
    act = torch.as_tensor(np.asarray(targets).reshape(len(targets), -1), dtype=torch.float32).to(device)
    mean, std = _column_stats(obs, torch.as_tensor(tr, device=device))
    obs.sub_(mean).div_(std)
    stats = {"obs_mean": mean.cpu().numpy(), "obs_std": std.cpu().numpy()}
    net = Net(cond.shape[1], targets.shape[1], s).to(device)
    scorer = Scorer(net, stats, device)
    t_all = torch.as_tensor(steps, device=device)
    y_all = torch.as_tensor(y, dtype=torch.float32, device=device)
    tr_idx, val_idx = np.flatnonzero(tr), torch.as_tensor(np.flatnonzero(val), device=device)
    batches = max(1, len(tr_idx) // s["batch_size"])
    opt = torch.optim.AdamW(net.parameters(), lr=s["lr"], betas=tuple(s["betas"]), weight_decay=s["weight_decay"])
    schedule = torch.optim.lr_scheduler.LinearLR(opt, 1.0, s["lr_end"], total_iters=epochs * batches)
    best, best_state, history = float("inf"), None, []
    for _ in range(epochs):
        net.train()
        for b in np.array_split(rng.permutation(tr_idx), batches):
            b = torch.as_tensor(b, device=device)
            logit, z = net(obs[b], act[b], t_all[b])
            loss = F.binary_cross_entropy_with_logits(logit, y_all[b]) + s["contrastive_weight"] * contrastive(
                z, y_all[b], rng, s["contrastive_margin"]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            schedule.step()
        net.eval()
        with torch.no_grad():
            # in parts: with explored episodes too, the states of `Transport` take 31 GB of the GPU, and the
            # validation states would be copied twice more (indexing, LayerNorm)
            total = 0.0
            for v in torch.split(val_idx, 50000):
                logit, _ = net(obs[v], act[v], t_all[v])
                total += float(F.binary_cross_entropy_with_logits(logit, y_all[v], reduction="sum"))
            val_loss = total / len(val_idx)
        history.append(val_loss)
        if val_loss < best:
            best, best_state = val_loss, {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    scorer.net = net.eval()
    return scorer, {
        "val_loss": history,
        "best_epoch": int(np.argmin(history)),
        "best_val_loss": best,
        "train_samples": int(tr.sum()),
        "val_samples": int(val.sum()),
    }


# -- choosing chunks ------------------------------------------------------------------------------------


def _base(stream):
    return tuple(stream) if isinstance(stream, (tuple, list)) else (int(stream),)


def _candidate(policy, obs, step, base, j, kind, scale):
    """Candidate j, generated from its own seed stream (the same j gives the same chunk anywhere)."""
    soe = kind == "soe"
    chunk = policy.predict_chunk(obs, step, (*base, CANDIDATE + j), "soe" if soe else None, scale if soe else None)
    return chunk, policy.last_seed, policy.last_eps, policy.last_cond, policy.last_targets


class Selector:
    """Chooses each chunk among candidates (rollout.run_segment's ``selector``): by the scorer, or at
    random in mode "mixed_random" (no scorer; only the chosen candidate is generated, which gives
    the same chunk as generating all of them, since each has its own seed stream). "plain"
    candidates are the policy's own samples; "soe" candidates explore with SOE's latent noise of
    scale ``scale``. ``plan`` lists the candidates to generate and ``choose`` picks one of them, so
    that vec_rollout.py can generate many episodes' candidates in one batch.
    """

    def __init__(self, scorer, mode, scale):
        if (scorer is None) != (mode == "mixed_random"):
            raise ValueError("mode mixed_random takes no scorer; every other mode needs one")
        self.scorer, self.mode, self.kinds, self.scale = scorer, mode, MODES[mode], scale

    def plan(self, step, stream):
        """The candidates (j, kind) to generate at ``step``."""
        if self.scorer is None:
            j = int(np.random.default_rng(derive_seed((*_base(stream), PICK), step)).integers(len(self.kinds)))
            return [(j, self.kinds[j])]
        return list(enumerate(self.kinds))

    def choose(self, step, plan, cands):
        """The index into ``plan`` of the chosen candidate, and what to record; ``cands`` as
        ``_candidate`` returns them."""
        if self.scorer is None:
            return 0, {"kind": plan[0][1], "candidate": plan[0][0]}
        scores = self.scorer.score(
            np.stack([c[3] for c in cands]), np.stack([c[4] for c in cands]), np.full(len(cands), step)
        )
        i = int(np.argmax(scores))
        return i, {"kind": plan[i][1], "candidate": plan[i][0], "scores": scores.round(4).tolist()}

    def __call__(self, policy, obs, step, stream):
        plan = self.plan(step, stream)
        cands = [_candidate(policy, obs, step, _base(stream), j, kind, self.scale) for j, kind in plan]
        i, info = self.choose(step, plan, cands)
        policy.queue_chunk(*cands[i])
        return info


class CoinFlip:
    """Collects the scorer's training episodes: each chunk is the policy's own (candidate 0) or SOE's
    (candidate 5, as in "mixed") with equal chance, by a coin with its own seed stream."""

    def __init__(self, scale):
        self.scale = scale

    def soe(self, step, stream):
        return bool(np.random.default_rng(derive_seed((*_base(stream), COIN), step)).integers(2))

    def plan(self, step, stream):
        return [(5, "soe")] if self.soe(step, stream) else [(0, "plain")]

    def choose(self, step, plan, cands):
        return 0, {"kind": plan[0][1], "candidate": plan[0][0]}

    def __call__(self, policy, obs, step, stream):
        plan = self.plan(step, stream)
        cands = [_candidate(policy, obs, step, _base(stream), j, kind, self.scale) for j, kind in plan]
        i, info = self.choose(step, plan, cands)
        policy.queue_chunk(*cands[i])
        return info


class Periodic(CoinFlip):
    """SOE's chunk at the steps that are multiples of ``period``, the policy's own otherwise: with
    ``period`` 16 and 8 steps played per chunk, every other chunk explores, so that a new exploration
    begins about as often as with SOE's 20-step chunks."""

    def __init__(self, scale, period):
        super().__init__(scale)
        self.period = period

    def soe(self, step, stream):
        return step % self.period == 0
