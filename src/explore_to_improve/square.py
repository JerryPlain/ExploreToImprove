"""RoboMimic's task Square, many scenes at a time on a CPU: a Franka arm puts a square nut over a square peg.

The physics, the arm's controller and the test for success are those of robosuite 1.4.1, as in RoboMimic's data. What is
added here is that every moment can be saved and loaded again exactly. MuJoCo's own state is not enough for that: the
gripper integrates its command over time, the solver starts from its last solution, the last torques still act for a
moment, and the controller remembers the pose in which the arm began. All of it is kept here in one row of numbers, so
that a robot can go back to any moment of an attempt and try something else.
"""

from __future__ import annotations

import multiprocessing
import os
import sys
import types
from concurrent.futures import ProcessPoolExecutor

import numpy as np

STEPS = 400  # an attempt has at most so many actions, twenty in a second
CHUNK = 10  # so many of them are planned at once
FAR = np.arctanh(0.4) / 10  # so far must the hand be from the middle of the nut (robosuite: 1 - tanh(10 d) < 0.6)

# The columns of a state. The first 45 numbers are MuJoCo's: the time, all joints and all speeds.
MUJOCO = slice(0, 45)
JAWS, NUT = slice(8, 10), slice(10, 17)  # the two fingers; the nut's place and quaternion
HAND, HAND_AXES = slice(45, 48), slice(48, 57)  # where the hand is, and its axes as a matrix
COMMAND = slice(57, 67)  # what led here: a place for the hand, the first two axes of its turn, and open or close
GRIPPER, TORQUES, SOLVER, REST = slice(67, 69), slice(69, 78), slice(78, 99), slice(99, 106)
COLUMNS = REST.stop


def axes_of(quaternions: np.ndarray) -> np.ndarray:
    """Rotation matrices (..., 3, 3) from unit quaternions (..., 4), the real part first."""
    w, x, y, z = np.moveaxis(quaternions, -1, 0)
    rows = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    return np.moveaxis(np.array(rows), (0, 1), (-2, -1))


def two_axes(matrices: np.ndarray) -> np.ndarray:
    """The first two columns of rotation matrices, one after the other: six numbers without jumps."""
    return np.concatenate([matrices[..., 0], matrices[..., 1]], axis=-1)


def matrices_from(axes: np.ndarray) -> np.ndarray:
    """Rotation matrices from two axes that need not be quite perpendicular or of length one."""
    first = axes[..., :3] / np.linalg.norm(axes[..., :3], axis=-1, keepdims=True)
    second = axes[..., 3:] - (first * axes[..., 3:]).sum(-1, keepdims=True) * first
    second /= np.linalg.norm(second, axis=-1, keepdims=True)
    return np.stack([first, second, np.cross(first, second)], axis=-1)


class SquareWorld:
    """Many copies of the scene at once, each in a process of its own. One state is one row of numbers.

    An action is a move of the hand, seen from where it is when the plan is made: x, y, z, the first two axes of its turn,
    and -1 to open or 1 to close the gripper.
    """

    steps, chunk = STEPS, CHUNK

    def __init__(self, workers: int | None = None):
        self.workers = workers or min(8, os.cpu_count() or 1)
        self.pool = ProcessPoolExecutor(self.workers, multiprocessing.get_context("spawn"), _open_scene)
        self.peg, self.height = self.pool.submit(_peg).result()

    def close(self) -> None:
        self.pool.shutdown()

    def _share(self, work, *rows: np.ndarray) -> np.ndarray:
        """Give every process a part of the rows."""
        parts = [np.array_split(part, min(len(part), 4 * self.workers)) for part in rows]
        return np.concatenate(list(self.pool.map(work, *parts)))

    def scenes(self, first: int, count: int) -> np.ndarray:
        """The first states of the scenes with these numbers. The same number is always the same scene."""
        return self._share(_scenes, np.arange(first, first + count))

    def recorded(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """A demonstration of RoboMimic, its states (n, 45) and actions (n, 7), as a path like those of a policy.

        Its actions are small moves from wherever the hand is; here they become places to go to.
        """
        path = self._share(_see, states)
        path[:, REST] = states[0, 1:8]
        push = np.clip(actions[:, :6], -1, 1) * [0.05, 0.05, 0.05, 0.5, 0.5, 0.5]
        turns = _turns(push[:, 3:]) @ path[:, HAND_AXES].reshape(-1, 3, 3)
        commands = np.concatenate([path[:, HAND] + push[:, :3], two_axes(turns), np.sign(actions[:, 6:])], axis=1)
        path[1:, COMMAND] = commands[:-1]
        end = path[-1:].copy()  # what the last action leads to was not recorded: only its command counts
        end[:, COMMAND] = commands[-1:]
        return np.concatenate([path, end])

    def run(self, states: np.ndarray, plans: np.ndarray) -> np.ndarray:
        """Carry out a plan (n, m, 10) in every state: the states (n, m, columns) on the way."""
        turned = states[:, None, HAND_AXES].reshape(-1, 1, 3, 3)
        goals = np.empty_like(plans)
        goals[..., :3] = states[:, None, HAND] + plans[..., :3]
        goals[..., 3:9] = two_axes(turned @ matrices_from(plans[..., 3:9]))
        goals[..., 9] = np.where(plans[..., 9] > 0, 1, -1)
        return self._share(_act, states, goals)

    def actions(self, states: np.ndarray, path: np.ndarray) -> np.ndarray:
        """The other way round: the plan (n, m, 10) that leads from every state along its path (n, m, columns)."""
        goals = path[..., COMMAND]
        back = states[:, None, HAND_AXES].reshape(-1, 1, 3, 3).swapaxes(-1, -2)
        turned = two_axes(back @ matrices_from(goals[..., 3:9]))
        return np.concatenate([goals[..., :3] - states[:, None, HAND], turned, goals[..., 9:]], axis=-1)

    def solved(self, states: np.ndarray) -> np.ndarray:
        """robosuite's own test: is the nut around the peg, low enough, and the hand not in the middle of it?"""
        nut = states[..., NUT][..., :3]
        around = (np.abs(nut[..., :2] - self.peg[:2]) < 0.03).all(axis=-1)
        away = np.linalg.norm(states[..., HAND] - nut, axis=-1) > FAR
        return around & (nut[..., 2] < self.height + 0.05) & away

    def observe(self, states: np.ndarray) -> np.ndarray:
        """What a policy sees, (n, 33): the hand, the fingers, the nut, and how they lie to one another and to the peg."""
        hand, turned = states[:, HAND], states[:, HAND_AXES].reshape(-1, 3, 3)
        nut, axes = states[:, NUT][:, :3], axes_of(states[:, NUT][:, 3:])
        way = np.einsum("nji,nj->ni", turned, nut - hand)
        return np.concatenate(
            [hand, two_axes(turned), states[:, JAWS], states[:, COMMAND][:, 9:], nut, two_axes(axes), way]
            + [two_axes(turned.swapaxes(1, 2) @ axes), nut - self.peg],
            axis=1,
        )


# ------------------------------------------------------------------- in the processes, each with a scene of its own

_env = None


def _open_scene() -> None:
    global _env
    # Nothing is drawn here. But robosuite wants a graphics library (EGL) as soon as it is imported, unless its
    # private settings say otherwise; without this, it would not start on a machine that has none.
    sys.modules["robosuite.macros_private"] = settings = types.ModuleType("robosuite.macros_private")
    settings.MUJOCO_GPU_RENDERING = False
    os.environ["MUJOCO_GL"] = "disabled"
    os.environ["OMP_NUM_THREADS"] = "1"
    import robosuite
    from robosuite.controllers import load_controller_config

    controller = load_controller_config(default_controller="OSC_POSE")
    controller["control_delta"] = False  # a command is a place to go to, not a small move
    _env = robosuite.make(
        "NutAssemblySquare",
        robots="Panda",
        controller_configs=controller,
        control_freq=20,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        hard_reset=False,
        ignore_done=True,
    )


def _peg() -> tuple[np.ndarray, float]:
    return np.array(_env.sim.data.body_xpos[_env.peg1_body_id]), float(_env.table_offset[2])


def _save(command: np.ndarray) -> np.ndarray:
    """All that the simulation needs to go on from here, and where the hand is."""
    sim, robot, row = _env.sim, _env.robots[0], np.empty(COLUMNS)
    row[MUJOCO] = sim.get_state().flatten()
    row[HAND], row[HAND_AXES] = sim.data.site_xpos[robot.eef_site_id], sim.data.site_xmat[robot.eef_site_id]
    row[COMMAND], row[GRIPPER] = command, robot.gripper.current_action
    row[TORQUES], row[SOLVER], row[REST] = sim.data.ctrl, sim.data.qacc_warmstart, robot.controller.initial_joint
    return row


def _load(row: np.ndarray) -> None:
    sim, robot = _env.sim, _env.robots[0]
    sim.set_state_from_flattened(row[MUJOCO])
    sim.data.ctrl[:], sim.data.qacc_warmstart[:] = row[TORQUES], row[SOLVER]
    robot.gripper.current_action, robot.controller.initial_joint = row[GRIPPER].copy(), row[REST].copy()
    robot.controller.new_update = True


def _scenes(numbers: np.ndarray) -> np.ndarray:
    rows = []
    for number in numbers:
        np.random.seed([7, int(number)])  # robosuite draws from numpy's global generator
        _env.reset()
        _env.robots[0].gripper.current_action = np.zeros(2)
        _env.sim.data.ctrl[:] = _env.sim.data.qacc_warmstart[:] = 0
        axes = np.array(_env.sim.data.site_xmat[_env.robots[0].eef_site_id]).reshape(3, 3)
        place = _env.sim.data.site_xpos[_env.robots[0].eef_site_id]
        rows.append(_save(np.concatenate([place, two_axes(axes), [-1]])))
    return np.array(rows)


def _see(states: np.ndarray) -> np.ndarray:
    """The rows of recorded states, of which only MuJoCo's part is known."""
    rows, robot = np.zeros((len(states), COLUMNS)), _env.robots[0]
    for row, state in zip(rows, states):
        _env.sim.set_state_from_flattened(state)
        _env.sim.forward()
        row[MUJOCO] = state
        row[HAND] = _env.sim.data.site_xpos[robot.eef_site_id]
        row[HAND_AXES] = _env.sim.data.site_xmat[robot.eef_site_id]
        row[COMMAND] = np.concatenate([row[HAND], two_axes(row[HAND_AXES].reshape(3, 3)), [-1]])
    return rows


def _act(rows: np.ndarray, goals: np.ndarray) -> np.ndarray:
    """robosuite's own loop: in every action, the controller turns the goal into new torques 25 times."""
    from robosuite.utils.transform_utils import mat2quat, quat2axisangle

    ticks = round(_env.control_timestep / _env.model_timestep)
    after = np.empty((*goals.shape[:2], COLUMNS))
    for row, plan, path in zip(rows, goals, after):
        _load(row)
        turns = matrices_from(plan[:, 3:9])
        for step, goal in enumerate(plan):
            action = np.concatenate([goal[:3], quat2axisangle(mat2quat(turns[step])), goal[9:]])
            for tick in range(ticks):
                _env.sim.forward()
                _env.robots[0].control(action, policy_step=tick == 0)
                _env.sim.step()
            _env.sim.forward()  # so that the place of the hand belongs to this moment
            path[step] = _save(goal)
    return after


def _turns(vectors: np.ndarray) -> np.ndarray:
    """Rotation matrices (n, 3, 3) from axes times angles (n, 3)."""
    angles = np.linalg.norm(vectors, axis=1, keepdims=True)
    axes = vectors / np.maximum(angles, 1e-12)
    return axes_of(np.concatenate([np.cos(angles / 2), np.sin(angles / 2) * axes], axis=1))
