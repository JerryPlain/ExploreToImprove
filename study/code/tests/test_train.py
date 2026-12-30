"""Training samples and the joint training of policy and exploration path (selfimprove/train.py).

Each observation must be paired with the targets of the next H actions (SOE's pairing), the targets
must turn back into the same absolute actions, every sample must be drawn once before any is drawn
again, and the exploration path's losses must train only the exploration path: the policy's own
encoder and denoiser get exactly the gradients of its own loss. In Diffusion Policy's setting the
windows, epochs, moving average and held-out demonstrations must be Diffusion Policy's.
"""

import numpy as np
import pytest
import torch
from selfimprove import actions as A
from selfimprove.diffusion_policy import DiffusionPolicy
from selfimprove.train import Order, Samples, train

META = {"cam_image": {"shape": [3, 20, 20], "type": "rgb"}, "robot0_eef_pos": {"shape": [3], "type": "low_dim"}}
LO, HI = A.bounds([-1, -1, -1], [1, 1, 1], 1)  # identity normalization


def _trajectory(length, rng):
    obs = {
        "cam_image": rng.integers(0, 256, (length, 20, 20, 3), dtype=np.uint8),
        "robot0_eef_pos": rng.uniform(-0.2, 0.2, (length, 3)),
    }
    return obs, rng.uniform(-0.5, 0.5, (length, A.ABS_ARM))


def _model(latent_dim=4):
    torch.manual_seed(0)
    return DiffusionPolicy(
        META,
        A.ABS_ARM,
        horizon=4,
        crop_shape=(16, 16),
        image_features=8,
        down_dims=(16, 32),
        latent_dim=latent_dim,
        latent_hidden_dim=16,
    )


def test_each_observation_gets_the_next_actions():
    obs, acts = _trajectory(6, np.random.default_rng(0))
    s = Samples([(obs, acts)], META, 3, LO, HI, 1, torch.device("cpu"))
    assert len(s) == 5  # the last step has no sample
    for t in range(5):
        expected = acts[A.chunk_indices(6, t, 3)]
        expected[:, :3] -= obs["robot0_eef_pos"][t]  # offset from the end effector at t
        assert np.allclose(s.targets[t].numpy(), expected, atol=1e-6)
    assert A.chunk_indices(6, 3, 3) == [4, 5, 5]  # padded with the last action
    batch, _ = s.batch(torch.tensor([2]))
    assert torch.equal(batch["cam_image"][0], torch.as_tensor(obs["cam_image"][2]).permute(2, 0, 1).float() / 255)


def test_targets_turn_back_into_the_actions():
    rng = np.random.default_rng(1)
    lo, hi = A.bounds(rng.uniform(-1, 0, (2, 3)), rng.uniform(0.5, 1.5, (2, 3)), 2)
    actions, eef = rng.uniform(-0.5, 0.5, (20, 2 * A.ABS_ARM)), rng.uniform(-0.3, 0.3, (2, 3))
    targets = A.to_targets(actions, eef, lo, hi)
    assert np.allclose(A.from_targets(targets, eef, lo, hi), actions)
    assert np.allclose(targets[:, :3], 2 * (actions[:, :3] - eef[0]) / (hi[:3] - lo[:3]))  # SOE's scaled offset


def test_every_sample_is_drawn_once_before_any_again():
    order = Order(10, torch.Generator().manual_seed(0))
    first, second = order.take(7), order.take(7)
    assert sorted(torch.cat([first, second[:3]]).tolist()) == list(range(10))


def _grads(model):
    return {k: None if p.grad is None else p.grad.clone() for k, p in model.named_parameters()}


def test_exploration_losses_train_only_the_exploration_path():
    rng = np.random.default_rng(2)
    s = Samples([_trajectory(12, rng)], META, 4, LO, HI, 1, torch.device("cpu"))
    obs, targets = s.batch(torch.arange(8))
    model = _model()
    model.train()
    torch.manual_seed(3)
    model.backward(model.losses(obs, targets))
    joint = _grads(model)
    model.zero_grad(set_to_none=True)
    torch.manual_seed(3)
    model.losses(obs, targets)["plain"].backward()
    alone = _grads(model)
    for k in joint:
        if k.startswith("exploration."):
            assert joint[k] is not None and joint[k].abs().sum() > 0 and alone[k] is None, k
        else:
            assert torch.equal(joint[k], alone[k]), k
    assert all(p.requires_grad for p in model.parameters()), "backward must not leave anything frozen"


def test_training_runs_and_samples_every_mode():
    rng = np.random.default_rng(3)
    s = Samples([_trajectory(10, rng), _trajectory(8, rng)], META, 4, LO, HI, 1, torch.device("cpu"))
    model = _model()
    log = train(model, s, iterations=2, batch_size=4, lr=1e-3, weight_decay=0.0, seed=0, log_every=1)
    assert len(log) == 2 and {"plain", "explored", "kl"} <= set(log[0])
    obs, _ = s.batch(torch.arange(3))
    for explore, scale in ((None, None), ("soe", 2.0), ("sime", 0.5)):
        assert model.sample_actions(obs, explore, scale).shape == (3, 4, A.ABS_ARM)


def test_only_successful_reruns_become_training_data(tmp_path):
    import pickle
    from types import SimpleNamespace as NS

    import pandas as pd
    from selfimprove.train import successful_reruns

    rng = np.random.default_rng(4)
    (tmp_path / "tables").mkdir()
    (tmp_path / "data" / "episodes").mkdir(parents=True)
    rows = []
    for index, attempt, success in ((3, 0, False), (3, 1, True), (7, 4, True)):
        obs, acts = _trajectory(5 + attempt, rng)
        seg = NS(obs=[{k: v[t] for k, v in obs.items()} for t in range(len(acts))], actions=list(acts))
        with open(tmp_path / "data" / "episodes" / f"{index:04d}_t{attempt}.pkl", "wb") as f:
            pickle.dump({"episode": NS(segment=seg)}, f)
        rows.append({"index": index, "attempt": attempt, "success": success})
    pd.DataFrame(rows).to_csv(tmp_path / "tables" / "reruns.csv", index=False)
    trajs = successful_reruns([tmp_path], list(META))
    assert [len(a) for _, a in trajs] == [6, 9]  # the two successes, in table order
    assert trajs[0][0]["cam_image"].shape == (6, 20, 20, 3) and trajs[0][0]["cam_image"].dtype == np.uint8


# -- Diffusion Policy's setting, as UF-OPS uses it -----------------------------------------------------


def _two_frame_model(obs_steps=2, sampler="ddpm"):
    torch.manual_seed(0)
    return DiffusionPolicy(
        META,
        A.ABS_ARM,
        horizon=4,
        crop_shape=(16, 16),
        image_features=None,
        down_dims=(16, 32),
        latent_dim=4,
        latent_hidden_dim=16,
        obs_steps=obs_steps,
        sampler=sampler,
        num_inference_steps=100,
    )


def test_samples_with_history_hold_the_earlier_frames():
    rng = np.random.default_rng(5)
    a, b = _trajectory(5, rng), _trajectory(4, rng)
    s = Samples([a, b], META, 3, LO, HI, 1, torch.device("cpu"), obs_steps=2)
    assert len(s) == 4 + 3
    # sample 0: trajectory a at t = 0, frames (0, 0); sample 2: t = 2, frames (1, 2); sample 4: b at t = 0,
    # its first frame twice
    assert s.history[0].tolist() == [0, 0] and s.history[2].tolist() == [1, 2] and s.history[4].tolist() == [4, 4]
    batch, _ = s.batch(torch.tensor([2]))
    assert batch["cam_image"].shape == (1, 2, 3, 20, 20)
    assert torch.equal(batch["cam_image"][0, 0], torch.as_tensor(a[0]["cam_image"][1]).permute(2, 0, 1).float() / 255)


def test_history_condition_is_each_frame_encoded_in_turn():
    model = _two_frame_model().eval()
    rng = np.random.default_rng(6)
    s = Samples([_trajectory(6, rng)], META, 4, LO, HI, 1, torch.device("cpu"), obs_steps=2)
    obs, _ = s.batch(torch.tensor([3]))
    with torch.no_grad():
        cond = model.encode(obs)
        one = [model.encoder({k: v[:, j] for k, v in obs.items()}) for j in range(2)]
    assert model.encoder.output_dim == 512 + 3  # all of ResNet-18's pooled features
    assert torch.allclose(cond, torch.cat(one, dim=1), rtol=1e-5, atol=1e-5)  # one batch vs one at a time


def test_ddpm_sampling_is_reproducible_and_trains():
    rng = np.random.default_rng(7)
    s = Samples([_trajectory(10, rng), _trajectory(8, rng)], META, 4, LO, HI, 1, torch.device("cpu"), obs_steps=2)
    model = _two_frame_model()
    log = train(
        model, s, iterations=3, batch_size=4, lr=1e-4, weight_decay=1e-6, seed=0, log_every=1, warmup=1, ema=True
    )
    assert len(log) == 3
    obs, _ = s.batch(torch.arange(2))
    torch.manual_seed(1)
    first = model.sample_actions(obs)
    torch.manual_seed(1)
    assert torch.equal(model.sample_actions(obs), first)
    torch.manual_seed(2)
    assert not torch.equal(model.sample_actions(obs), first)
    assert model.sample_actions(obs, "soe", 2.0).shape == (2, 4, A.ABS_ARM)


def test_ema_follows_diffusion_policy_and_its_weights_are_kept():
    from selfimprove.train import EMA

    model = _two_frame_model()
    ema = EMA(model)
    decays = []
    for _ in range(3):
        ema.update(model)
        decays.append(ema.last_decay)
    assert decays[0] == 0.0 and decays[1] == 0.0 and np.isclose(decays[2], 1 - 2**-0.75)
    rng = np.random.default_rng(8)
    s = Samples([_trajectory(10, rng)], META, 4, LO, HI, 1, torch.device("cpu"), obs_steps=2)
    trained = _two_frame_model()
    saved = []
    train(
        trained,
        s,
        iterations=2,
        batch_size=4,
        lr=1e-3,
        weight_decay=0.0,
        seed=0,
        log_every=1,
        warmup=1,
        ema=True,
        save=lambda m, it: saved.append({k: v.clone() for k, v in m.state_dict().items()}),
    )
    assert all(torch.equal(saved[-1][k], v) for k, v in trained.state_dict().items())  # the average is what remains


def _dp_windows(length, horizon, obs_steps, execute):
    """What Diffusion Policy's SequenceSampler gives, derived again: window starts -pad_before ... length -
    horizon + pad_after, values outside the trajectory are its first or last; the observations are the
    window's first obs_steps steps."""
    pad_before, pad_after = obs_steps - 1, execute - 1
    out = []
    for start in range(-pad_before, length - horizon + pad_after + 1):
        steps = [min(max(i, 0), length - 1) for i in range(start, start + horizon)]
        out.append((steps[:obs_steps], steps))
    return out


def test_windows_are_diffusion_policys():
    for length in (17, 23, 40):
        ours = [
            ([max(0, t - j) for j in range(1, -1, -1)], A.window_indices(length, t, 16, 2))
            for t in range(A.window_count(length, 16, 2, 8))
        ]
        assert ours == _dp_windows(length, 16, 2, 8)


def test_diffusion_policy_samples_are_absolute_windows():
    rng = np.random.default_rng(11)
    obs, acts = _trajectory(12, rng)
    s = Samples(
        [(obs, acts)], META, 4, LO, HI, 1, torch.device("cpu"), obs_steps=2, convention="diffusion_policy", execute=2
    )
    assert len(s) == 12 - 4 + 2 + 2 - 1
    for t in range(len(s)):
        assert np.allclose(s.targets[t].numpy(), A.normalize(acts[A.window_indices(12, t, 4, 2)], LO, HI), atol=1e-6)
        assert s.history[t].tolist() == [max(0, t - 1), t]
    assert torch.equal(s.obs["cam_image"][5], torch.as_tensor(obs["cam_image"][5]).permute(2, 0, 1))


def test_epochs_are_permutations_with_a_smaller_last_batch():
    order = Order(10, torch.Generator().manual_seed(0), by_epoch=True)
    batches = [order.take(4) for _ in range(6)]
    assert [len(b) for b in batches] == [4, 4, 2, 4, 4, 2]
    for epoch in (batches[:3], batches[3:]):
        assert sorted(torch.cat(epoch).tolist()) == list(range(10))


def test_validation_mask_is_diffusion_policys():
    from selfimprove.train import validation_mask

    mask = validation_mask(300, 0.02, 42)
    assert mask.sum() == 6
    assert np.array_equal(
        np.flatnonzero(mask), np.sort(np.random.default_rng(seed=42).choice(300, size=6, replace=False))
    )
    assert validation_mask(10, 0.02, 0).sum() == 1 and not validation_mask(10, 0.0, 0).any()


@pytest.mark.parametrize("by_epoch", [False, True])
def test_a_stopped_training_continues_as_if_it_had_not_stopped(tmp_path, by_epoch):
    """Stopping after every iteration and continuing from the saved state, in a fresh model each time as a new
    program would, must give the same weights and losses as one uninterrupted training (sample order, crops,
    noise, schedule, moving average)."""
    rng = np.random.default_rng(9)
    s = Samples([_trajectory(12, rng), _trajectory(9, rng)], META, 4, LO, HI, 1, torch.device("cpu"), obs_steps=2)
    settings = dict(
        iterations=5,
        batch_size=4,
        lr=1e-3,
        weight_decay=1e-6,
        seed=0,
        log_every=2,
        warmup=2,
        ema=True,
        by_epoch=by_epoch,
    )
    whole = _two_frame_model()
    whole_log = train(whole, s, **settings)
    state, parts = tmp_path / "state.pt", 0
    while True:
        part = _two_frame_model()
        part_log = train(part, s, **settings, state=state, deadline=0.0)  # past the deadline: one iteration per part
        parts += 1
        if not state.exists():
            break
    assert parts == 5
    assert all(torch.equal(v, part.state_dict()[k]) for k, v in whole.state_dict().items())
    drop = ("seconds",)
    assert [{k: v for k, v in r.items() if k not in drop} for r in part_log] == [
        {k: v for k, v in r.items() if k not in drop} for r in whole_log
    ]


def test_a_new_path_trains_alone_on_the_frozen_policy():
    """scripts/train_exploration.py: only the path's weights change, its moving average copies the path and not
    the policy, and the policy ends with the averaged path."""
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "train_exploration.py"
    spec = importlib.util.spec_from_file_location("train_exploration", script)
    te = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(te)
    policy = _two_frame_model()
    frozen = {k: v.clone() for k, v in policy.state_dict().items() if not k.startswith("exploration.")}
    path = {k: v.clone() for k, v in policy.state_dict().items() if k.startswith("exploration.")}
    rng = np.random.default_rng(9)
    s = Samples([_trajectory(10, rng)], META, 4, LO, HI, 1, torch.device("cpu"), obs_steps=2)
    model = te.PathAlone(policy)
    assert sum(p.numel() for p in model.parameters()) == sum(v.numel() for v in path.values())
    policy.train()
    log = train(
        model, s, iterations=3, batch_size=4, lr=1e-3, weight_decay=0.0, seed=0, log_every=1, warmup=1, ema=True
    )
    assert set(log[0]) == {"iteration", "lr", "seconds", "loss", "explored", "kl"}
    after = policy.state_dict()
    assert all(torch.equal(after[k], v) for k, v in frozen.items())
    assert any(not torch.equal(after[k], v) for k, v in path.items())
    assert model.path is policy.exploration
