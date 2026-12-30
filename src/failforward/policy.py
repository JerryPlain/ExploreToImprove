"""A small policy that learns from demonstrations: from what it sees to the next few actions.

It learns by flow matching, the simplest relative of a diffusion policy: it starts from random numbers and turns them, in
a few steps, into a plan. Other random numbers give another plan, and that is why a second try can succeed.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

FLOW_STEPS = 10
EPOCHS = 640  # how often a policy sees every moment of its lessons


class Network(nn.Module):
    """How the numbers of a plan should move, given the time on the way (0 random, 1 a plan) and what the policy sees."""

    def __init__(self, seen: int, planned: int, width: int = 256, depth: int = 3):
        super().__init__()
        self.enter = nn.Linear(planned + seen + 8, width)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
            for _ in range(depth)
        )
        self.leave = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, planned))

    def forward(self, plan: torch.Tensor, time: torch.Tensor, seen: torch.Tensor) -> torch.Tensor:
        waves = time[:, None] * torch.tensor([1.0, 2.0, 4.0, 8.0], dtype=time.dtype) * torch.pi
        x = self.enter(torch.cat([plan, waves.sin(), waves.cos(), seen], dim=1))
        for block in self.blocks:
            x = x + block(x)
        return self.leave(x)


class Policy:
    """Plans the next few actions at once. The noise (n, ``size``) decides which of the possible plans it takes."""

    def __init__(self, network: nn.Module, seen: tuple[np.ndarray, np.ndarray], done: tuple[np.ndarray, np.ndarray]):
        self.network = network.double().eval()
        self.seen, self.done = seen, done  # the mean and the spread of what it has seen and done
        self.size = done[0].size

    @torch.inference_mode()
    def plan(self, observations: np.ndarray, noise: np.ndarray) -> np.ndarray:
        """The plans (n, actions, numbers of an action)."""
        seen, plan = torch.from_numpy((observations - self.seen[0]) / self.seen[1]), torch.from_numpy(noise)
        for step in range(FLOW_STEPS):
            time = torch.full((len(plan),), step / FLOW_STEPS, dtype=plan.dtype)
            plan = plan + self.network(plan, time, seen) / FLOW_STEPS
        # rounded, so that the last digits do not depend on what else is planned at the same time
        return np.round(plan.numpy().reshape(-1, *self.done[0].shape) * self.done[1] + self.done[0], 9)


def lessons(world, episodes: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """What there is to learn from successful episodes: every moment, and the actions that followed it.

    An episode is the array of its states. After its last state, the last action goes on.
    """
    seen, done = [], []
    for path in episodes:
        last = len(path) - 1
        ahead = np.minimum(np.arange(last)[:, None] + np.arange(1, world.chunk + 1), last)
        seen.append(world.observe(path[:-1]))
        done.append(world.actions(path[:-1], path[ahead]))
    return np.concatenate(seen), np.concatenate(done)


def train(
    world, episodes: list[np.ndarray], seed: int, epochs: float = EPOCHS, batch: int = 256, rate: float = 1e-3
) -> Policy:
    """A new policy that has learned to act as in these episodes."""
    torch.manual_seed(seed)
    seen, done = lessons(world, episodes)
    updates = max(1, round(epochs * len(seen) / batch))
    scale_seen, scale_done = ((data.mean(0), data.std(0) + 1e-3) for data in (seen, done))
    x = torch.as_tensor((seen - scale_seen[0]) / scale_seen[1], dtype=torch.float32)
    y = torch.as_tensor((done - scale_done[0]) / scale_done[1], dtype=torch.float32).flatten(1)
    network = Network(x.shape[1], y.shape[1])
    average = AveragedModel(
        network, multi_avg_fn=get_ema_multi_avg_fn(0.999)
    )  # it acts more smoothly than the last one
    optimizer = torch.optim.AdamW(network.parameters(), lr=rate, weight_decay=1e-4, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, rate, total_steps=updates, pct_start=0.05)
    for update in range(updates):
        rows, time = torch.randint(len(x), (batch,)), torch.rand(batch)
        noise, plan = torch.randn(batch, y.shape[1]), y[rows]
        loss = (network(torch.lerp(noise, plan, time[:, None]), time, x[rows]) - (plan - noise)).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if update >= updates // 4:
            average.update_parameters(network)
    return Policy(average.module, scale_seen, scale_done)
