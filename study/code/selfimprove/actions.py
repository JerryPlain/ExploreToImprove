"""Absolute end-effector actions with a 6D rotation: what the policies of this study predict.

RoboMimic's datasets store delta actions for the OSC controller: per arm 3 position, 3 axis-angle
rotation and 1 gripper value, relative to the current pose. They are converted to the controller's
goal, i.e. where each step tells the end effector to go: 3 position, 6 rotation (the first two rows
of the rotation matrix, PyTorch3D's ``matrix_to_rotation_6d``) and the unchanged gripper value; 10
per arm (20 for `Transport`). Policies predict these, and rollouts map them back to axis-angle and
run the controller with ``control_delta=False``.

Two ways to train on them. SOE's: the observation at step t with the actions t+1 ... t+H, positions
as offsets from the end effector (``chunk_indices``, ``to_targets``). Diffusion Policy's: a window
that starts at the first observation step, positions absolute (``window_indices``, ``normalize``).
Both are normalized to [-1, 1] by the positions' range.

The conversion and its check (``convert``, ``step_errors``, ``to_env_action``) are adapted from
Diffusion Policy (https://github.com/real-stanford/diffusion_policy, MIT, see THIRD_PARTY.md):
``RobomimicAbsoluteActionConverter`` in diffusion_policy/common/robomimic_util.py,
diffusion_policy/model/common/rotation_transformer.py, and ``undo_transform_action`` in
diffusion_policy/env_runner/robomimic_image_runner.py.
"""

import copy

import h5py
import numpy as np
import pytorch3d.transforms as pt
import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.obs_utils as ObsUtils
import torch
from robomimic.config import config_factory
from scipy.spatial.transform import Rotation

ARM = 7  # delta action per arm: 3 position, 3 axis-angle, 1 gripper
ABS_ARM = 10  # absolute action per arm: 3 position, 6 rotation, 1 gripper


def axis_angle_to_6d(rotvec):
    return pt.matrix_to_rotation_6d(pt.axis_angle_to_matrix(torch.as_tensor(rotvec))).numpy()


def rotation_6d_to_axis_angle(r6):
    return pt.matrix_to_axis_angle(pt.rotation_6d_to_matrix(torch.as_tensor(r6))).numpy()


def to_env_action(action):
    """An absolute action (10 per arm) as the controller takes it: 3 position, 3 axis-angle, 1 gripper."""
    action = np.asarray(action)
    arms = action.reshape(*action.shape[:-1], -1, ABS_ARM)
    out = np.concatenate([arms[..., :3], rotation_6d_to_axis_angle(arms[..., 3:9]), arms[..., 9:]], axis=-1)
    return out.reshape(*action.shape[:-1], -1)


def env_meta(dataset_path, absolute):
    """The dataset's environment metadata; ``absolute`` switches the OSC controller to absolute goals."""
    meta = copy.deepcopy(FileUtils.get_env_metadata_from_dataset(dataset_path))
    if absolute:
        meta["env_kwargs"]["controller_configs"]["control_delta"] = False
    return meta


def make_env(dataset_path, absolute):
    """A low-dim environment for converting and checking actions (no images needed).

    The observation keys are those of robomimic's default BC config, as in Diffusion Policy's converter;
    they include the end-effector pose that ``step_errors`` reads.
    """
    ObsUtils.initialize_obs_utils_with_config(config_factory(algo_name="bc"))
    env = EnvUtils.create_env_from_metadata(
        env_meta=env_meta(dataset_path, absolute), render=False, render_offscreen=False, use_image_obs=False
    )
    assert env.env.robots[0].controller.use_delta != absolute
    return env


def convert(env, states, actions):
    """Absolute actions of one demonstration, from its states and delta actions.

    ``env`` uses the dataset's delta controller. At every step the state is restored and each arm's
    controller is given the delta action; its goal position and orientation are the absolute action.

    One change to Diffusion Policy's code: the controller reads the end-effector pose only when its
    ``new_update`` flag is set, which ``run_controller`` does after every step but restoring a state
    does not. There the first step of every demonstration therefore starts from a stale
    pose (whatever the environment held before, for a new environment its randomly perturbed reset pose),
    and the check leaves that step out because its error is high. Setting the flag after each restore
    gives the first step its true goal; all later steps are unchanged, bit for bit.

    One fault is left as it was in the study: while an arm is told not to turn at all, the controller keeps
    its old goal orientation. In `Transport`, that is so for one arm in the first step of nearly every
    demonstration. Its first absolute rotation is then a leftover, of the demonstration converted before or
    of the reset pose: 14 to 16 degrees off in the median, and different in every conversion. SOE's setting
    never trains on the first action; Diffusion Policy's does, in one step of each demonstration.
    """
    stacked = actions.reshape(*actions.shape[:-1], -1, ARM)
    goal_pos = np.zeros(stacked.shape[:-1] + (3,), dtype=stacked.dtype)
    goal_ori = np.zeros(stacked.shape[:-1] + (6,), dtype=stacked.dtype)
    for i in range(len(states)):
        env.reset_to({"states": states[i]})
        for arm, robot in enumerate(env.env.robots):
            robot.controller.new_update = True  # read the restored pose (see above)
            robot.control(stacked[i, arm], policy_step=True)
            goal_pos[i, arm] = robot.controller.goal_pos
            goal_ori[i, arm] = axis_angle_to_6d(Rotation.from_matrix(robot.controller.goal_ori).as_rotvec())
    absolute = np.concatenate([goal_pos, goal_ori, stacked[..., [-1]]], axis=-1)
    return absolute.reshape(*actions.shape[:-1], -1)


def step_errors(env, states, actions, eef_pos, eef_quat, absolute, skip=1):
    """Diffusion Policy's check of a conversion: from every recorded state, one step of the given
    actions must reach the next recorded state. Returns the largest error over the demonstration (after
    the first ``skip`` steps, which it leaves out as not representative): state vector, end-effector
    position (m) and rotation (rad) of arm 0."""
    next_states, next_pos, next_quat = [], [], []
    for i in range(len(states)):
        env.reset_to({"states": states[i]})
        env.step(to_env_action(actions[i]) if absolute else actions[i])
        obs = env.get_observation()
        next_states.append(env.get_state()["states"])
        next_pos.append(obs["robot0_eef_pos"])
        next_quat.append(obs["robot0_eef_quat"])
    state_err = np.abs(states[1:] - np.array(next_states)[:-1])[skip:].max()
    pos_err = np.linalg.norm(eef_pos[1:] - np.array(next_pos)[:-1], axis=-1)[skip:].max()
    turn = Rotation.from_quat(eef_quat[1:]) * Rotation.from_quat(np.array(next_quat)[:-1]).inv()
    rot_err = turn.magnitude()[skip:].max()
    return {"state": float(state_err), "pos": float(pos_err), "rot": float(rot_err)}


def replay_success(env, model_xml, states, actions, absolute):
    """Run a whole demonstration open loop from its first state; whether the task succeeds.

    A stricter check than ``step_errors``: small errors add up over the episode. The delta actions
    are replayed the same way, as the reference.
    """
    env.reset_to({"model": model_xml, "states": states[0]})
    for a in actions:
        env.step(to_env_action(a) if absolute else a)
        if env.is_success()["task"]:
            return True
    return False


# -- what the policy predicts ---------------------------------------------------------------------
#
# SOE's policies predict normalized absolute actions with the position relative to the current
# end-effector position. Actions and end-effector position are normalized first and then subtracted, so
# the target is the offset scaled by 2 / (max - min). The bounds are fixed per task (in the task's
# config): the range of the positions over all its demonstrations. Rotation and gripper already lie in
# [-1, 1] and keep the bounds [-1, 1], i.e. are unchanged.


def chunk_indices(length, t, horizon):
    """The actions trained for the observation at step t in SOE's pairing: steps t+1 ... t+horizon, the
    last action repeated past the end."""
    return [min(i, length - 1) for i in range(t + 1, t + 1 + horizon)]


def window_indices(length, t, horizon, obs_steps):
    """Diffusion Policy's pairing: the observations at steps t-obs_steps+1 ... t are trained with the
    actions of the same steps onward, t-obs_steps+1 ... t-obs_steps+horizon, the first and the last action
    repeated outside the trajectory (its SequenceSampler with pad_before obs_steps - 1). The action of
    step t, the first one played, is at position obs_steps - 1."""
    start = t - obs_steps + 1
    return [min(max(i, 0), length - 1) for i in range(start, start + horizon)]


def window_count(length, horizon, obs_steps, execute):
    """Diffusion Policy's number of windows of a trajectory (pad_after execute - 1): the observation
    steps t = 0 ... length - horizon + execute + obs_steps - 2."""
    return length - horizon + execute + obs_steps - 1


def low_dim_bounds(dataset_path, keys):
    """Range of each low-dim observation key over all steps of all demonstrations, per dimension:
    Diffusion Policy's normalization statistics (its replay buffer holds every demonstration,
    validation ones included)."""
    lo, hi = {}, {}
    with h5py.File(dataset_path, "r") as f:
        for name in f["data"]:
            for k in keys:
                x = f[f"data/{name}/obs/{k}"][()].astype(np.float32)
                lo[k] = np.minimum(lo.get(k, np.inf), x.min(0))
                hi[k] = np.maximum(hi.get(k, -np.inf), x.max(0))
    return {k: (lo[k], hi[k]) for k in keys}


def global_low_dim_bounds(dataset_path, keys):
    """Diffusion Policy's normalization of a low-dim policy's observation (robomimic_replay_lowdim_dataset,
    ``normalizer_from_stat``): one scale for every dimension, 1 / M with M the largest absolute value of
    any of ``keys`` over all steps of all demonstrations, and no offset. As bounds (-M, M) per key, which
    ObsEncoder's range normalizer turns into the same, up to float rounding (scalars, broadcast over
    each key's dimensions)."""
    per_key = low_dim_bounds(dataset_path, keys)
    m = float(max(max(np.abs(lo).max(), np.abs(hi).max()) for lo, hi in per_key.values()))
    return {k: (-m, m) for k in keys}


def position_bounds(dataset_path, arms):
    """Position bounds of a task, per arm and axis: the range of the absolute positions over all its
    demonstrations (a config's ``position_min`` and ``position_max``). In SOE's setting the training
    target is a chunk's offset from the end effector, which can fall outside [-1, 1]; the sampler clips
    there, as SOE's does.
    """
    lo, hi = np.full((arms, 3), np.inf), np.full((arms, 3), -np.inf)
    with h5py.File(dataset_path, "r") as f:
        for name in f["data"]:
            a = f[f"data/{name}/actions"][()].reshape(-1, arms, ABS_ARM)[..., :3]
            lo, hi = np.minimum(lo, a.min(0)), np.maximum(hi, a.max(0))
    return lo, hi


def bounds(position_min, position_max, arms):
    """Min-max bounds of an absolute action: the given position bounds, [-1, 1] for the rest."""
    lo, hi = -np.ones(ABS_ARM * arms), np.ones(ABS_ARM * arms)
    position_min, position_max = np.reshape(position_min, (arms, 3)), np.reshape(position_max, (arms, 3))
    for arm in range(arms):
        at = slice(arm * ABS_ARM, arm * ABS_ARM + 3)
        lo[at], hi[at] = position_min[arm], position_max[arm]
    return lo, hi


def normalize(x, lo, hi):
    return (x - lo) / (hi - lo) * 2.0 - 1.0


def unnormalize(x, lo, hi):
    return (x + 1.0) / 2.0 * (hi - lo) + lo


def _positions(eef_pos, lo, hi):
    """The end-effector positions (..., arms, 3) laid out as an action and normalized like one."""
    eef_pos = np.asarray(eef_pos)
    arms = eef_pos.shape[-2]
    full = np.zeros(eef_pos.shape[:-2] + (arms, ABS_ARM))
    full[..., :3] = eef_pos
    return normalize(full.reshape(*eef_pos.shape[:-2], -1), lo, hi), np.tile(np.r_[np.ones(3), np.zeros(7)], arms) > 0


def to_targets(actions, eef_pos, lo, hi):
    """Training targets of a chunk of absolute actions (H, A), at end-effector positions (arms, 3)."""
    offset, is_pos = _positions(eef_pos, lo, hi)
    targets = normalize(actions, lo, hi)
    targets[..., is_pos] -= offset[is_pos]
    return targets


def from_targets(targets, eef_pos, lo, hi):
    """Absolute actions from predicted targets (H, A) at end-effector positions (arms, 3)."""
    offset, is_pos = _positions(eef_pos, lo, hi)
    targets = np.array(targets, dtype=np.float64)
    targets[..., is_pos] += offset[is_pos]
    return unnormalize(targets, lo, hi)
