"""SOE's way to explore: plan as if the scene were a little different, not with noise on the actions.

This is the exploration path of SOE (Jin et al., 2025, arXiv 2509.19292), written anew for the small policy of this
package. What the policy sees is squeezed through 16 numbers. A price on every bit of information keeps in them little
more than what matters for the plan, so a step in these numbers leads to another plan that makes sense:

    mean, spread = p(seen),    z = mean + alpha * spread * noise,    plan = policy(q(z))

The policy itself stays exactly as it is, as in SOE, where neither of the two new losses reaches it.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .policy import EPOCHS, Policy, lessons

NUMBERS, HIDDEN = 16, 128  # as in SOE
PRICE = 1e-3  # of a bit of information (beta in the paper)


def _layers(enter: int, leave: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(enter, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, leave)
    )


class Explorer:
    """A policy that explores. It is used like any other: ``plan(seen, noise)`` and ``size``.

    Of its random numbers, the last 16 decide where it explores. ``alpha`` says how far: 0 not at all, 2 as in SOE.
    """

    def __init__(self, policy: Policy, squeeze: nn.Module, unfold: nn.Module, alpha: float = 2.0):
        self.policy, self.alpha = policy, alpha
        self.squeeze, self.unfold = squeeze.double().eval(), unfold.double().eval()
        self.seen, self.done, self.size = policy.seen, policy.done, policy.size + NUMBERS

    @torch.inference_mode()
    def imagine(self, observations: np.ndarray, noise: np.ndarray) -> np.ndarray:
        """What it plans for instead of what it sees, given 16 random numbers for each."""
        seen = torch.from_numpy((observations - self.seen[0]) / self.seen[1])
        mean, spread = self.squeeze(seen).chunk(2, dim=1)
        z = mean + self.alpha * (spread / 2).exp() * torch.from_numpy(noise)
        return self.unfold(z).numpy() * self.seen[1] + self.seen[0]

    def plan(self, observations: np.ndarray, noise: np.ndarray) -> np.ndarray:
        return self.policy.plan(self.imagine(observations, noise[:, -NUMBERS:]), noise[:, :-NUMBERS])


class Briefly:
    """Explores only in the first plans of an attempt and leaves the rest to the policy.

    Two plans are one second. For attempts that all go on from the same moment.
    """

    def __init__(self, explorer: Explorer, plans: int = 2):
        self.explorer, self.size, self.left = explorer, explorer.size, plans

    def plan(self, observations: np.ndarray, noise: np.ndarray) -> np.ndarray:
        self.left -= 1
        if self.left >= 0:
            return self.explorer.plan(observations, noise)
        return self.explorer.policy.plan(observations, noise[:, : self.explorer.policy.size])


def learn_to_explore(
    world, policy: Policy, episodes: list[np.ndarray], seed: int, epochs: float = EPOCHS, batch: int = 256, rate=1e-3
) -> Explorer:
    """Train the second path on the lessons of the policy, which is not changed."""
    torch.manual_seed(seed)
    seen, done = lessons(world, episodes)
    x = torch.as_tensor((seen - policy.seen[0]) / policy.seen[1], dtype=torch.float32)
    y = torch.as_tensor((done - policy.done[0]) / policy.done[1], dtype=torch.float32).flatten(1)
    squeeze, unfold = _layers(x.shape[1], 2 * NUMBERS), _layers(NUMBERS, x.shape[1])
    network = policy.network.float().requires_grad_(False)
    updates = max(1, round(epochs * len(x) / batch))
    optimizer = torch.optim.AdamW([*squeeze.parameters(), *unfold.parameters()], lr=rate, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, rate, total_steps=updates, pct_start=0.05)
    for _ in range(updates):
        rows, time = torch.randint(len(x), (batch,)), torch.rand(batch)
        noise, plan = torch.randn(batch, y.shape[1]), y[rows]
        mean, spread = squeeze(x[rows]).chunk(2, dim=1)  # the spread as the logarithm of its square
        imagined = unfold(mean + (spread / 2).exp() * torch.randn_like(mean))
        act = (network(torch.lerp(noise, plan, time[:, None]), time, imagined) - (plan - noise)).square().mean()
        told = 0.5 * (mean.square() + spread.exp() - 1 - spread).sum(dim=1).mean()  # how much z says about the scene
        optimizer.zero_grad(set_to_none=True)
        (act + PRICE * told).backward()
        optimizer.step()
        schedule.step()
    network.double()
    return Explorer(policy, squeeze, unfold)
