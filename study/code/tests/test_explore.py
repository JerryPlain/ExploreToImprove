"""SOE's exploration path and SIME's noise (selfimprove/explore.py) do what the papers' formulas say."""

import pytest
import torch
from selfimprove.explore import ExplorationPath, sime_condition
from torch.distributions import Normal, kl_divergence


def _path():
    torch.manual_seed(0)
    return ExplorationPath(cond_dim=12, latent_dim=4, hidden_dim=32)


def test_exploring_decodes_the_noisy_latent():
    """c~ = q(mu + alpha * sigma * eps); with alpha = 0 it is the same for every eps."""
    path, cond = _path().double(), torch.randn(5, 12, dtype=torch.double)
    eps = torch.randn(5, 4, dtype=torch.double)
    with torch.no_grad():
        mu, log_var = path.p(cond).chunk(2, dim=-1)
        sigma = log_var.exp().sqrt()
        assert all(torch.allclose(a, b) for a, b in zip(path.describe(cond), (mu, sigma)))
        assert torch.allclose(path.explore(cond, eps, 2.0), path.q(mu + 2.0 * sigma * eps))
        assert torch.allclose(path.explore(cond, eps, 0.0), path.explore(cond, -eps, 0.0))
        rows = torch.tensor([[2.0], [0.7], [0.0], [2.0], [1.0]], dtype=torch.double)  # an alpha for every row
        alone = [path.explore(cond[i : i + 1], eps[i : i + 1], float(rows[i])) for i in range(5)]
        assert torch.allclose(path.explore(cond, eps, rows), torch.cat(alone))


def test_kl_is_the_divergence_from_the_standard_normal():
    path, cond = _path().double(), torch.randn(6, 12, dtype=torch.double)
    _, kl = path.training_sample(cond)
    mu, sigma = path.describe(cond)
    expected = kl_divergence(Normal(mu, sigma), Normal(torch.zeros_like(mu), torch.ones_like(sigma)))
    assert torch.allclose(kl, expected.sum(-1).mean())


def test_p_and_q_are_three_linear_layers_that_start_orthogonal():
    path = _path()
    for net, sizes in ((path.p, (12, 32, 32, 8)), (path.q, (4, 32, 32, 12))):
        linear = [m for m in net if isinstance(m, torch.nn.Linear)]
        assert [m.in_features for m in linear] + [linear[-1].out_features] == list(sizes)
        for m in linear:
            w = m.weight if m.in_features >= m.out_features else m.weight.T
            assert torch.allclose(w @ w.T, torch.eye(len(w)), atol=1e-5) and not m.bias.any()


def test_the_losses_train_only_the_path():
    """The gradient stops at c, and the network behind the path gets none either."""
    path, encoder, denoiser = _path(), torch.nn.Linear(3, 12), torch.nn.Linear(12, 2)
    explored, kl = path.training_sample(encoder(torch.randn(7, 3)))
    path.backward(denoiser(explored).pow(2).mean(), 0.1 * kl)
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in path.parameters())
    assert all(p.grad is None for m in (encoder, denoiser) for p in m.parameters())


def test_sime_adds_more_noise_the_further_the_denoising_is():
    cond, noise = torch.randn(3, 12), torch.randn(3, 12)
    for step, t in ((99, 0.01), (50, 0.5), (0, 1.0)):  # the denoising steps count down
        out = sime_condition(cond, torch.tensor(step), 0.5, noise)
        assert torch.allclose(out, cond + 0.5 * t * noise, atol=1e-6)
    torch.manual_seed(1)
    drawn = sime_condition(cond, torch.tensor(0), 0.5)
    torch.manual_seed(1)
    assert torch.equal(drawn, sime_condition(cond, torch.tensor(0), 0.5, torch.randn_like(cond)))
    with pytest.raises(AssertionError):
        torch.testing.assert_close(drawn, sime_condition(cond, torch.tensor(0), 0.5))  # fresh noise at every call
