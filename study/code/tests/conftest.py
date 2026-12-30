"""Shared fixtures. Tests that need a dataset, or a GPU to draw images, are skipped where it is missing.

Environment variables:
    SELFIMPROVE_TEST_CONFIG       the config whose task the tests in the simulator use (default: square_lowdim)
    SELFIMPROVE_TEST_HORIZON      length of the episodes in test_branch.py (default: 160, shorter than the task's)
    SELFIMPROVE_TEST_CHECKPOINT   the policy that acts in test_branch.py: a trained one of that config in SOE's
                                  setting (data/ckpt/last.pt of a scripts/train_policy.py run); by default a small
                                  untrained one
"""

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from selfimprove.config import load_config

CONFIG = os.environ.get("SELFIMPROVE_TEST_CONFIG", "square_lowdim")
TEST_HORIZON = int(os.environ.get("SELFIMPROVE_TEST_HORIZON", "160"))


@pytest.fixture(scope="session")
def cfg():
    return load_config(CONFIG)


@pytest.fixture(scope="session")
def dataset(cfg):
    path = Path(cfg["task"]["dataset"])
    if not path.is_file():
        pytest.skip(f"{path} not found (scripts/make_dataset.py)")
    return path


@pytest.fixture(scope="session")
def env(cfg, dataset):
    from selfimprove import task

    return task.make_env(dataset, cfg["policy"]["obs"], absolute=True, images=False)  # physics only


@pytest.fixture(scope="session")
def policy(cfg):
    """What test_branch.py checks does not depend on what the policy has learned: an untrained one in SOE's
    setting (one frame, chunks of 20 played in full, the exploration path) will do."""
    from selfimprove import policy as P

    P.make_deterministic()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    checkpoint = os.environ.get("SELFIMPROVE_TEST_CHECKPOINT")
    if checkpoint:
        return P.load_policy(checkpoint)
    given = cfg["policy"]
    small = {
        "obs": {k: m for k, m in given["obs"].items() if m["type"] == "low_dim"},
        **{k: given[k] for k in ("action_dim", "position_min", "position_max")},
        "chunk": 20,
        "crop": None,
        "image_features": None,
        "num_inference_steps": 20,
        "latent_dim": 16,
        "latent_hidden_dim": 128,
        "down_dims": [32, 64],
        "kl_weight": 1e-3,
    }
    torch.manual_seed(0)
    return P.ChunkPolicy(P.build_model(small), small, torch.device("cpu"))


@pytest.fixture(scope="session")
def policy_env(cfg, dataset, policy):
    """The environment the policy acts in: absolute actions, and the images of its cameras."""
    obs = policy.model.obs_meta
    if any(m["type"] == "rgb" for m in obs.values()) and os.environ.get("MUJOCO_GL") != "egl":
        pytest.skip("camera images need a GPU (MUJOCO_GL=egl)")
    from selfimprove import task

    return task.make_env(dataset, obs, absolute=True)


@pytest.fixture(scope="session")
def episodes(policy_env, policy):
    """A few policy episodes from fixed initial states, reused by several tests."""
    from selfimprove import rollout as R

    np.random.seed(1234)
    out = []
    for i in range(3):
        init = R.sample_initial_state(policy_env)
        out.append(R.run_episode(policy_env, policy, init, seed=500 + i, horizon=TEST_HORIZON))
    return out
