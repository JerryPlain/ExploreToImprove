"""The policy at run time (selfimprove/diffusion_policy.py, selfimprove/policy.py).

Images are cropped at random in training and at the centre in evaluation, or used whole without a crop
shape (SOE's setting); a chunk predicted from the same seed stream and step is the same, so branches can
replay episodes; and the executor plays a whole chunk before it predicts the next one, turning the
policy's targets back into absolute actions.
"""

import numpy as np
import pytest
import torch
from selfimprove import actions as A
from selfimprove.diffusion_policy import ObsEncoder, SinusoidalPosEmb
from selfimprove.policy import ChunkPolicy, build_model

POLICY = {
    "obs": {"cam_image": {"shape": [3, 20, 20], "type": "rgb"}, "robot0_eef_pos": {"shape": [3], "type": "low_dim"}},
    "action_dim": A.ABS_ARM,
    "chunk": 4,
    "crop": [16, 16],
    "image_features": 8,
    "num_inference_steps": 5,
    "latent_dim": 4,
    "latent_hidden_dim": 16,
    "down_dims": [32, 64],
    "kl_weight": 1e-3,
    "position_min": [-1, -1, 0],
    "position_max": [1, 1, 2],
}


def test_crop_is_random_in_training_and_central_in_evaluation():
    enc = ObsEncoder(POLICY["obs"], crop_shape=(16, 16), image_features=8)
    images = torch.arange(2 * 3 * 20 * 20, dtype=torch.float32).reshape(2, 3, 20, 20)
    enc.eval()
    assert torch.equal(enc.crop(images), images[..., 2:18, 2:18])
    enc.train()
    torch.manual_seed(0)
    crops = [enc.crop(images) for _ in range(20)]
    tops = {int((c[0, 0, 0, 0] - images[0, 0, 0, 0]) // 20) for c in crops}
    assert tops <= set(range(4)) and len(tops) > 1  # offsets in [0, 20 - 16)


def test_no_crop_shape_uses_whole_images():
    """SOE's setting has no crop shape: images are used whole, in training too."""
    enc = ObsEncoder(POLICY["obs"], crop_shape=None, image_features=8)
    images = torch.rand(2, 3, 20, 20)
    for mode in (enc.train, enc.eval):
        mode()
        assert torch.equal(enc.crop(images), images)


def test_same_stream_and_step_give_the_same_chunk_played_in_full():
    torch.manual_seed(0)
    model = build_model(POLICY)
    policy = ChunkPolicy(model, POLICY, torch.device("cpu"))
    obs = {"cam_image": np.random.default_rng(0).random((3, 20, 20)), "robot0_eef_pos": np.array([0.1, 0.2, 1.0])}
    first = policy.predict_chunk(obs, step=40, stream=(1, 2))
    assert np.array_equal(policy.predict_chunk(obs, step=40, stream=(1, 2)), first)
    assert not np.array_equal(policy.predict_chunk(obs, step=40, stream=(1, 3)), first)
    torch.manual_seed(policy.last_seed)
    targets = model.sample_actions({k: torch.as_tensor(v, dtype=torch.float32)[None] for k, v in obs.items()})[0]
    lo, hi = A.bounds(POLICY["position_min"], POLICY["position_max"], 1)
    assert np.allclose(
        A.from_targets(targets.numpy(), obs["robot0_eef_pos"][None], lo, hi),
        policy.predict_chunk(obs, step=40, stream=(1, 3)),
    )
    policy.reset()
    played = [policy.act(obs, step, stream=(1, 2)) for step in range(40, 44)]
    assert np.array_equal(np.array(played), first) and policy.queue_length() == 0


def test_soe_noise_is_recorded_and_is_the_noise_used():
    torch.manual_seed(0)
    model = build_model(POLICY)
    policy = ChunkPolicy(model, POLICY, torch.device("cpu"))
    obs = {"cam_image": np.random.default_rng(0).random((3, 20, 20)), "robot0_eef_pos": np.array([0.1, 0.2, 1.0])}
    policy.predict_chunk(obs, step=40, stream=(1, 2))
    assert policy.last_eps is None
    explored = policy.predict_chunk(obs, step=40, stream=(1, 2), explore="soe", scale=2.0)
    eps = policy.last_eps
    assert eps.shape == (POLICY["latent_dim"],)
    # the first draw after encoding the observation
    torch.manual_seed(policy.last_seed)
    with torch.no_grad():
        cond = model.encoder({k: torch.as_tensor(v, dtype=torch.float32)[None] for k, v in obs.items()})
        mu, _ = model.exploration.describe(cond)
        assert np.array_equal(eps, torch.randn_like(mu)[0].numpy())
    assert np.array_equal(policy.predict_chunk(obs, step=40, stream=(1, 2), explore="soe", scale=2.0), explored)
    policy.predict_chunk(obs, step=40, stream=(1, 2), explore="sime", scale=0.5)
    assert policy.last_eps is None


def test_given_soe_noise_reuses_a_stored_exploration():
    """The eps of a successful exploration is used again: with its own seed it gives the same chunk back;
    with a new seed only the diffusion noise is new."""
    torch.manual_seed(0)
    model = build_model(POLICY)
    policy = ChunkPolicy(model, POLICY, torch.device("cpu"))
    obs = {"cam_image": np.random.default_rng(0).random((3, 20, 20)), "robot0_eef_pos": np.array([0.1, 0.2, 1.0])}
    explored = policy.predict_chunk(obs, step=40, stream=(1, 2), explore="soe", scale=2.0)
    eps = policy.last_eps
    again = policy.predict_chunk(obs, step=40, stream=(1, 2), explore="soe", scale=2.0, eps=eps)
    assert np.array_equal(again, explored) and np.array_equal(policy.last_eps, eps)
    new_seed = policy.predict_chunk(obs, step=40, stream=(1, 3), explore="soe", scale=2.0, eps=eps)
    assert np.array_equal(policy.last_eps, eps) and not np.array_equal(new_seed, explored)
    # a new seed with a given eps differs from that seed's own exploration only through eps
    own = policy.predict_chunk(obs, step=40, stream=(1, 3), explore="soe", scale=2.0)
    torch.manual_seed(policy.last_seed)
    with torch.no_grad():
        batch = {k: torch.as_tensor(v, dtype=torch.float32)[None] for k, v in obs.items()}
        direct = model.sample_actions(batch, "soe", 2.0, eps=eps)[0].numpy()
    lo, hi = A.bounds(POLICY["position_min"], POLICY["position_max"], 1)
    assert np.allclose(A.from_targets(direct, obs["robot0_eef_pos"][None], lo, hi), new_seed)
    assert not np.array_equal(own, new_seed)
    other = policy.predict_chunk(obs, step=40, stream=(1, 2), explore="soe", scale=2.0, eps=eps + 1.0)
    assert not np.array_equal(other, explored)
    with pytest.raises(ValueError):
        policy.predict_chunk(obs, step=40, stream=(1, 2), explore="sime", scale=0.5, eps=eps)


def test_encoder_output_is_recorded_and_does_not_change_the_chunk():
    torch.manual_seed(0)
    model = build_model(POLICY)
    policy = ChunkPolicy(model, POLICY, torch.device("cpu"))
    obs = {"cam_image": np.random.default_rng(1).random((3, 20, 20)), "robot0_eef_pos": np.array([0.1, 0.2, 1.0])}
    with torch.no_grad():
        cond = model.encoder({k: torch.as_tensor(v, dtype=torch.float32)[None] for k, v in obs.items()})[0].numpy()
    for explore, scale in ((None, None), ("soe", 2.0)):
        chunk = policy.predict_chunk(obs, step=20, stream=(1, 2), explore=explore, scale=scale)
        assert np.allclose(policy.last_cond, cond)  # before exploration replaces the condition
        policy.last_cond = None
        assert np.array_equal(policy.predict_chunk(obs, step=20, stream=(1, 2), explore=explore, scale=scale), chunk)


def test_execute_plays_only_the_first_actions_of_each_chunk():
    torch.manual_seed(0)
    model = build_model(POLICY)
    policy = ChunkPolicy(model, POLICY, torch.device("cpu"))
    obs = {"cam_image": np.random.default_rng(6).random((3, 20, 20)), "robot0_eef_pos": np.array([0.1, 0.2, 1.0])}
    first = policy.predict_chunk(obs, step=0, stream=(1, 2))
    second = policy.predict_chunk(obs, step=2, stream=(1, 2))
    policy.reset()
    policy.execute = 2
    played = [policy.act(obs, s, stream=(1, 2)) for s in range(4)]
    assert np.array_equal(np.array(played), np.concatenate([first[:2], second[:2]]))
    policy.queue_chunk(first, None, None, None, None)
    assert policy.queue_length() == 2


def test_history_policy_pads_at_the_start_and_remembers_what_it_saw():
    torch.manual_seed(0)
    cfg = dict(POLICY, obs_steps=2, sampler="ddpm", num_inference_steps=10)
    policy = ChunkPolicy(build_model(cfg), cfg, torch.device("cpu"))
    rng = np.random.default_rng(9)
    frames = [{"cam_image": rng.random((3, 20, 20)), "robot0_eef_pos": rng.random(3)} for _ in range(3)]
    first = policy._batch(frames[0])["cam_image"][0]
    assert torch.equal(first[0], first[1])  # nothing seen yet: the first frame twice
    policy.predict_chunk(frames[0], 0, (1, 2))
    assert policy._history == []  # predicting does not record
    policy.act(frames[0], 0, (1, 2))
    policy.act(frames[1], 1, (1, 2))
    b = policy._batch(frames[2])["cam_image"][0]
    assert torch.allclose(b[0], torch.as_tensor(frames[1]["cam_image"], dtype=torch.float32))
    assert torch.allclose(b[1], torch.as_tensor(frames[2]["cam_image"], dtype=torch.float32))
    policy.reset()
    assert policy._history == []


DP_POLICY = dict(
    POLICY,
    convention="diffusion_policy",
    obs_steps=2,
    chunk=6,
    execute=3,
    sampler="ddpm",
    num_inference_steps=10,
    step_embed_dim=16,
    low_dim_bounds={"robot0_eef_pos": [[-1, -1, 0], [1, 1, 2]]},
)


def test_diffusion_policy_convention_plays_from_the_current_step_absolute():
    """The chunk starts at the first observation step, so playing starts at position obs_steps - 1, and the
    targets are absolute positions (no end-effector offset)."""
    torch.manual_seed(0)
    policy = ChunkPolicy(build_model(DP_POLICY), DP_POLICY, torch.device("cpu"))
    assert policy.execute == 3
    obs = {"cam_image": np.random.default_rng(10).random((3, 20, 20)), "robot0_eef_pos": np.array([0.1, 0.2, 1.0])}
    chunk = policy.predict_chunk(obs, step=0, stream=(1, 2))
    assert np.allclose(chunk, A.unnormalize(policy.last_targets.astype(np.float64), policy.lo, policy.hi))
    policy.reset()
    played = [policy.act(obs, 0, stream=(1, 2))] + [policy.act(obs, s, stream=(1, 2)) for s in (1, 2)]
    assert np.array_equal(np.array(played), chunk[1:4])
    policy.queue_chunk(chunk, None, None, None, None)
    assert np.array_equal(np.array(policy._queue), chunk[1:4])
    policy.execute = None  # scripts without --execute
    assert policy.execute == 3
    with pytest.raises(ValueError):
        policy.execute = 8  # not what it was trained for
    with pytest.raises(ValueError):
        build_model(dict(DP_POLICY, low_dim_bounds=None))


def test_diffusion_policy_normalization_of_observations():
    """DP's LinearNormalizer before its encoder: images [0, 1] -> [-1, 1] before ImageNet's
    normalization, positions to [-1, 1] by their range, quaternions untouched, and the step
    embedding size from the config."""
    meta = {
        "cam_image": {"shape": [3, 20, 20], "type": "rgb"},
        "robot0_eef_pos": {"shape": [3], "type": "low_dim"},
        "robot0_eef_quat": {"shape": [4], "type": "low_dim"},
    }
    torch.manual_seed(0)
    dp = ObsEncoder(meta, (16, 16), None, low_dim_bounds={"robot0_eef_pos": [[0.0, -1.0, 2.0], [1.0, 1.0, 2.0]]})
    soe = ObsEncoder(meta, (16, 16), None)
    soe.load_state_dict(dp.state_dict())
    dp.eval(), soe.eval()
    img, quat = torch.rand(2, 3, 20, 20), torch.rand(2, 4)
    pos = torch.tensor([[0.0, -1.0, 2.0], [0.5, 1.0, 2.0]])
    out = dp({"cam_image": img, "robot0_eef_pos": pos, "robot0_eef_quat": quat})
    expected_pos = torch.tensor([[-1.0, -1.0, 0.0], [0.0, 1.0, 0.0]])  # a dimension without range is shifted to 0
    ref = soe({"cam_image": img * 2 - 1, "robot0_eef_pos": expected_pos, "robot0_eef_quat": quat})
    assert torch.allclose(out, ref)
    assert next(m for m in build_model(DP_POLICY).unet.modules() if isinstance(m, SinusoidalPosEmb)).dim == 16


def test_sampling_from_a_recorded_condition_gives_the_same_chunk():
    """scripts/plan_spread_rollouts.py draws plans at states the policy reached, from the condition its
    episodes recorded (``last_cond``): the same chunk as from the observation, with and without SOE."""
    torch.manual_seed(0)
    model = build_model(DP_POLICY).eval()
    obs = {"cam_image": torch.rand(2, 2, 3, 20, 20), "robot0_eef_pos": torch.rand(2, 2, 3)}
    for explore, scale in ((None, None), ("soe", 2.0)):
        torch.manual_seed(3)
        a = model.sample_actions(obs, explore, scale)
        cond = model.last_cond
        torch.manual_seed(3)
        assert torch.equal(model.sample_from_cond(cond, explore, scale), a)


LOWDIM_POLICY = dict(
    DP_POLICY,
    obs={"object": {"shape": [5], "type": "low_dim"}, "robot0_eef_pos": {"shape": [3], "type": "low_dim"}},
    crop=None,
    image_features=None,
    low_dim_bounds={"object": [-2.0, 2.0], "robot0_eef_pos": [-2.0, 2.0]},
)


def test_low_dim_policy_builds_no_image_encoder_and_divides_by_one_number():
    """A policy without cameras builds no ResNet, and Diffusion Policy's low-dim normalization (bounds
    (-M, M) for every key) divides the whole observation by M; it still predicts a chunk of absolute
    actions."""
    torch.manual_seed(0)
    model = build_model(LOWDIM_POLICY)
    assert len(model.encoder.nets) == 0
    assert not any("nets" in name for name, _ in model.named_parameters())
    obs = {"object": 3 * torch.randn(2, 5), "robot0_eef_pos": torch.randn(2, 3)}
    assert torch.allclose(model.encoder(obs), torch.cat([obs["object"], obs["robot0_eef_pos"]], -1) / 2.0, atol=1e-6)
    policy = ChunkPolicy(model, LOWDIM_POLICY, torch.device("cpu"))
    chunk = policy.predict_chunk(
        {"object": np.zeros(5), "robot0_eef_pos": np.array([0.1, 0.2, 1.0])}, step=0, stream=(1, 2)
    )
    assert chunk.shape == (LOWDIM_POLICY["chunk"], A.ABS_ARM) and np.isfinite(chunk).all()


def test_training_on_from_a_policy_starts_from_its_weights_and_refuses_other_settings(tmp_path):
    """``train_policy.py --init`` starts from exactly the saved weights, and only from a policy built with the
    same settings (network and normalization bounds)."""
    from selfimprove.policy import init_model, save_checkpoint

    torch.manual_seed(0)
    teacher = build_model(LOWDIM_POLICY)
    save_checkpoint(tmp_path / "last.pt", teacher, LOWDIM_POLICY)
    student = init_model(tmp_path / "last.pt", dict(LOWDIM_POLICY), torch.device("cpu"))
    assert all(torch.equal(a, b) for a, b in zip(teacher.state_dict().values(), student.state_dict().values()))
    cond = torch.randn(1, teacher.encoder.output_dim * teacher.obs_steps)
    torch.manual_seed(1)
    first = teacher.sample_from_cond(cond)
    torch.manual_seed(1)
    assert torch.equal(student.sample_from_cond(cond), first)
    with pytest.raises(ValueError, match="position_max"):
        init_model(tmp_path / "last.pt", dict(LOWDIM_POLICY, position_max=[2, 2, 2]), torch.device("cpu"))
