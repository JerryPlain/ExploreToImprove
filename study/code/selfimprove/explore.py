"""Two ways to explore with a diffusion policy: SOE's and SIME's.

This is a new implementation of the two papers' methods, written from their formulas. Below, c are the
observation features of a policy, c = E(o), and D is its denoiser, which makes actions from them.

SOE (Jin et al., https://arxiv.org/abs/2509.19292) puts a narrow bottleneck beside the policy:

    mu, log sigma^2 = p(c)
    z = mu + alpha * sigma * eps,   eps ~ N(0, I)
    c~ = q(z)
    actions = D(c~)

z has few numbers, here 16, and p says how far each of them may move in this situation (sigma). Noise in
z therefore changes what the policy does, but keeps it among things it knows. ``alpha`` sets how far it
goes; the study uses 2.

p and q are trained so that D makes the right actions from c~ too (with alpha = 1), and so that z stays
close to N(0, I): the policy's own loss from c~, plus ``kl_weight`` times KL(N(mu, sigma^2) || N(0, I)).
Both reach only p and q. The gradient stops at c, and D passes it on without changing itself, so the
policy is the one it would be without the exploration path.

SIME (Jin et al., https://arxiv.org/abs/2505.01396) trains nothing. At every denoising step D gets

    c + s * t * eps,   t = 1 - step / 100,   with fresh eps ~ N(0, I) at every step.

The denoising steps count down, so the noise grows while the actions take shape.
"""

import torch
import torch.nn as nn


def _three_layers(n_in, n_hidden, n_out):
    """Three linear layers with ReLU between them; orthogonal weights, zero biases."""
    layers = [nn.Linear(n_in, n_hidden), nn.Linear(n_hidden, n_hidden), nn.Linear(n_hidden, n_out)]
    for layer in layers:
        nn.init.orthogonal_(layer.weight)
        nn.init.zeros_(layer.bias)
    return nn.Sequential(layers[0], nn.ReLU(), layers[1], nn.ReLU(), layers[2])


class ExplorationPath(nn.Module):
    """SOE's p and q, for a policy whose observation features c have ``cond_dim`` numbers."""

    def __init__(self, cond_dim, latent_dim=16, hidden_dim=128):
        super().__init__()
        self.p = _three_layers(cond_dim, hidden_dim, 2 * latent_dim)
        self.q = _three_layers(latent_dim, hidden_dim, cond_dim)

    def describe(self, cond):
        """The situation as the latent sees it: mu and sigma, each (B, latent_dim)."""
        mu, log_var = self.p(cond).chunk(2, dim=-1)
        return mu, torch.exp(0.5 * log_var)

    def explore(self, cond, eps, alpha):
        """c~ for the latent noise ``eps`` (B, latent_dim); ``alpha`` is one number, or one per row (B, 1).

        It is written as c plus the way from c to q(z). Up to rounding that is q(z), but the study's
        episodes were computed like this, and an exact replay has to round alike.
        """
        mu, sigma = self.describe(cond)
        return cond + (self.q(mu + sigma * eps * alpha) - cond)

    def training_sample(self, cond):
        """c~ with alpha = 1 and the KL divergence (mean over the batch), both cut off from E."""
        mu, log_var = self.p(cond.detach()).chunk(2, dim=-1)
        explored = self.q(mu + torch.exp(0.5 * log_var) * torch.randn_like(mu))
        kl = -0.5 * (1 + log_var - mu**2 - log_var.exp()).sum(dim=-1)
        return explored, kl.mean()

    def backward(self, explored_loss, kl_loss):
        """Gradients of the path's two losses for p and q alone: D's weights get none."""
        own = list(self.parameters())
        explored_loss.backward(inputs=own, retain_graph=True)
        kl_loss.backward(inputs=own)


def sime_condition(cond, step, scale, noise=None, steps=100):
    """SIME's input of D at denoising step ``step`` (the scheduler's tensor, counting down from
    ``steps`` - 1 to 0). ``noise``: standard normal numbers drawn by the caller, else drawn here."""
    if noise is None:
        noise = torch.randn_like(cond)
    return cond + scale * noise * (1 - step / steps)
