"""Learning from the good parts of failed attempts: the labels of scripts/label_segments.py and the policy that
trains on them (selfimprove/diffusion_policy.py, selfimprove/train.py).

Labels must follow the value's change across each segment (the outcome after the last) and reach every
step of their segment; an advantage-conditioned policy trains only on labelled samples, asks for "good"
when it acts, and its condition for a scorer stays the observation features alone.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from selfimprove import actions as A
from selfimprove.diffusion_policy import BAD, GOOD, UNKNOWN, DiffusionPolicy
from selfimprove.train import Samples, train

path = Path(__file__).resolve().parents[1] / "scripts" / "label_segments.py"
spec = importlib.util.spec_from_file_location("label_segments", path)
L = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L)

META = {"robot0_eef_pos": {"shape": [3], "type": "low_dim"}}
LO, HI = A.bounds([-1, -1, -1], [1, 1, 1], 1)


def _model(indicator_dim=4):
    torch.manual_seed(0)
    return DiffusionPolicy(
        META,
        A.ABS_ARM,
        horizon=4,
        down_dims=(16, 32),
        step_embed_dim=16,
        num_inference_steps=5,
        indicator_dim=indicator_dim,
        p_unknown=0.25,
    )


def test_advantage_is_the_change_of_value_and_the_outcome_ends_it():
    adv = L.advantages([0.6, 0.64, 0.67, 0.25], success=False)
    assert np.allclose(adv, [0.04, 0.03, -0.42, -0.25])
    assert np.allclose(L.advantages([0.5, 0.9], success=True), [0.4, 0.1])


def test_every_step_takes_its_segments_label():
    labels = L.step_labels([0, 8, 16], [0.1, -0.2, 0.3], 20)
    assert labels.tolist() == [GOOD] * 8 + [BAD] * 8 + [GOOD] * 4
    with pytest.raises(ValueError):
        L.step_labels([8, 16], [0.1, 0.2], 20)


def test_a_margin_leaves_small_advantages_unknown():
    assert L.segment_labels([0.05, 0.01, -0.01, -0.05], margin=0.015).tolist() == [GOOD, UNKNOWN, UNKNOWN, BAD]
    assert L.segment_labels([0.01, -0.01, 0.0]).tolist() == [GOOD, BAD, BAD]  # no margin: A > 0 is good
    labels = L.step_labels([0, 4], [0.001, -0.3], 8, margin=0.015)
    assert labels.tolist() == [UNKNOWN] * 4 + [BAD] * 4


def test_samples_carry_labels_and_demonstrations_count_as_good():
    rng = np.random.default_rng(0)
    demo = ({"robot0_eef_pos": rng.uniform(-0.2, 0.2, (5, 3))}, rng.uniform(-0.5, 0.5, (5, A.ABS_ARM)))
    episode = (
        {"robot0_eef_pos": rng.uniform(-0.2, 0.2, (6, 3))},
        rng.uniform(-0.5, 0.5, (6, A.ABS_ARM)),
        np.array([GOOD, GOOD, BAD, BAD, BAD, GOOD]),
    )
    s = Samples([demo, episode], META, 3, LO, HI, 1, torch.device("cpu"))
    assert s.labels.tolist() == [GOOD] * 4 + [GOOD, GOOD, BAD, BAD, BAD]  # every step but the last of each
    assert Samples([demo], META, 3, LO, HI, 1, torch.device("cpu")).labels is None


def test_conditioned_policy_trains_on_labels_and_samples_good_by_default():
    rng = np.random.default_rng(1)
    episode = (
        {"robot0_eef_pos": rng.uniform(-0.2, 0.2, (12, 3))},
        rng.uniform(-0.5, 0.5, (12, A.ABS_ARM)),
        np.array([GOOD] * 6 + [BAD] * 6),
    )
    s = Samples([episode], META, 4, LO, HI, 1, torch.device("cpu"))
    model = _model()
    with pytest.raises(ValueError):
        model.losses(*s.batch(torch.arange(4)))  # labels are required
    log = train(model, s, iterations=3, batch_size=4, lr=1e-3, weight_decay=0.0, seed=0, log_every=1, warmup=1)
    assert len(log) == 3
    obs = {"robot0_eef_pos": torch.zeros(2, 3)}
    cond = model.encode(obs)
    torch.manual_seed(5)
    default = model.sample_from_cond(cond)
    assert model.last_cond.shape == cond.shape  # the scorer's input: observation features
    torch.manual_seed(5)
    unet = model.unet
    calls = []
    hook = unet.register_forward_hook(lambda m, i, o: calls.append(i[2][:, -4:].clone()))
    model.sample_from_cond(cond)
    hook.remove()
    good = model.indicator(torch.full((2,), GOOD))
    assert all(torch.allclose(c, good) for c in calls)  # asked for good at every denoising step
    assert default.shape == (2, 4, A.ABS_ARM)


def test_plain_policy_refuses_labels():
    model = _model(indicator_dim=0)
    with pytest.raises(ValueError):
        model.losses({"robot0_eef_pos": torch.zeros(2, 3)}, torch.zeros(2, 4, A.ABS_ARM), torch.tensor([GOOD, BAD]))
