"""Absolute actions (selfimprove/actions.py).

The 6D rotation must round-trip to the same axis-angle; an absolute action must map back to the
controller's 7 numbers per arm, for one and two arms; and a demonstration converted to absolute
actions must still succeed when run open loop from its first state with the absolute controller,
as it does with its delta actions. The conversion must not depend on what the environment did
before.
"""

from pathlib import Path

import h5py
import numpy as np
import pytest
from selfimprove import actions as A


def test_rotation_6d_round_trips():
    rotvec = np.random.default_rng(0).uniform(-1.5, 1.5, (200, 3))
    assert np.abs(A.rotation_6d_to_axis_angle(A.axis_angle_to_6d(rotvec)) - rotvec).max() < 1e-12


@pytest.mark.parametrize("arms", [1, 2])
def test_absolute_actions_map_back_to_the_controllers_layout(arms):
    rng = np.random.default_rng(1)
    rotvec = rng.uniform(-1.5, 1.5, (5, arms, 3))
    pos, grip = rng.uniform(-1, 1, (5, arms, 3)), rng.choice([-1.0, 1.0], (5, arms, 1))
    absolute = np.concatenate([pos, A.axis_angle_to_6d(rotvec), grip], -1).reshape(5, -1)
    env_action = A.to_env_action(absolute).reshape(5, arms, A.ARM)
    assert absolute.shape[-1] == arms * A.ABS_ARM
    assert np.allclose(env_action[..., :3], pos) and np.allclose(env_action[..., 3:6], rotvec)
    assert np.array_equal(env_action[..., 6:], grip)


def test_converted_demonstration_still_succeeds_and_conversion_is_repeatable(cfg):
    path = Path(cfg["task"]["dataset"]).parent / "low_dim_v141.hdf5"  # the same demonstrations, delta actions
    if not path.is_file():
        pytest.skip(f"{path} not found")
    env, abs_env = A.make_env(path, absolute=False), A.make_env(path, absolute=True)
    with h5py.File(path, "r") as f:
        demo = f["data/demo_0"]
        states, actions, xml = demo["states"][()], demo["actions"][()], demo.attrs["model_file"]
    first = A.convert(env, states, actions)
    env.reset()  # a different history must not change the result
    assert np.array_equal(A.convert(env, states, actions), first)
    assert first.shape == (len(actions), A.ABS_ARM)
    assert A.replay_success(env, xml, states, actions, absolute=False)
    assert A.replay_success(abs_env, xml, states, first, absolute=True)


def test_global_low_dim_bounds_is_one_number_over_all_keys(tmp_path):
    """Diffusion Policy's low-dim normalization: the largest absolute value of any key, any step, any
    demonstration, the same for every key."""
    path = tmp_path / "demos.hdf5"
    with h5py.File(path, "w") as f:
        f["data/demo_0/obs/object"] = np.array([[0.5, -3.0], [1.0, 0.0]])
        f["data/demo_0/obs/robot0_eef_pos"] = np.array([[2.5], [0.1]])
        f["data/demo_1/obs/object"] = np.array([[0.0, 1.0]])
        f["data/demo_1/obs/robot0_eef_pos"] = np.array([[-1.0]])
    assert A.global_low_dim_bounds(path, ["object", "robot0_eef_pos"]) == {
        "object": (-3.0, 3.0),
        "robot0_eef_pos": (-3.0, 3.0),
    }
