"""A small task to try everything on: a gantry robot picks up a square nut by its handle and puts it over a square peg.

It is a miniature of the task Square of RoboMimic and runs in MuJoCo on a CPU, a few hundred scenes at a time. Every state
can be saved and loaded again, which is all that the tools of this package ask from a simulator.
"""

from __future__ import annotations

import os
from importlib import resources

import mujoco
import numpy as np
from mujoco import rollout

STEPS = 60  # an episode has at most so many actions, ten in a second
CHUNK = 5  # so many of them are planned at once
TICKS = 25  # physics steps for each of them
PEG = np.array([0.12, 0.0])
OPEN = 0.024  # the jaws, each measured from the middle

# columns of a state: the time, 6 joints of the robot, the pose of the nut, all their speeds, and the last command
ROBOT, NUT, COMMAND = slice(1, 7), slice(7, 14), slice(26, 31)


def turn(quaternion: np.ndarray) -> np.ndarray:
    """The axes of the nut in the world, (n, 3, 3), from unit quaternions (n, 4)."""
    w, x, y, z = quaternion.T
    rows = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    return np.moveaxis(np.array(rows), 2, 0)


class NutWorld:
    """Many copies of the scene at once. One state is one row of numbers.

    An action is a move of the hand, seen from where it is when the plan is made: x, y, z, cosine and sine of the turn,
    and how far the jaws are open.
    """

    steps, chunk = STEPS, CHUNK

    def __init__(self, threads: int | None = None):
        self.model = mujoco.MjModel.from_xml_string(resources.files(__package__).joinpath("nut.xml").read_text())
        self.threads = threads or min(8, os.cpu_count() or 1)
        self.data = [mujoco.MjData(self.model) for _ in range(self.threads)]

    def scenes(self, first: int, count: int) -> np.ndarray:
        """The first states of the scenes with these numbers. The same number is always the same scene."""
        states = np.zeros((count, COMMAND.stop))
        for row, number in zip(states, range(first, first + count)):
            rng = np.random.default_rng([7, number])
            row[1:7] = [rng.uniform(-0.12, -0.04), rng.uniform(-0.05, 0.05), 0.11, 0, OPEN, OPEN]
            yaw = rng.uniform(-np.pi, np.pi)
            row[7:14] = [
                rng.uniform(-0.15, -0.03),
                rng.uniform(-0.09, 0.09),
                0.01,
                np.cos(yaw / 2),
                0,
                0,
                np.sin(yaw / 2),
            ]
            row[COMMAND] = row[1:6]
        return states

    def follow(self, states: np.ndarray, commands: np.ndarray) -> np.ndarray:
        """Send the hand to the places (n, m, 5), one after the other: the states (n, m, columns) on the way."""
        count, length, _ = commands.shape
        goals = np.empty((count, length + 1, 5))
        goals[:, 0] = states[:, COMMAND]
        goals[:, 1:, :4] = np.clip(commands[..., :4], [-0.2, -0.15, 0.002, -7], [0.2, 0.15, 0.15, 7])
        goals[:, 1:, 4] = np.where(commands[..., 4] > OPEN / 2, OPEN, 0)  # the jaws are open or closed
        part = np.linspace(0, 1, TICKS + 1)[1:, None]
        smooth = goals[:, :-1, None] * (1 - part) + goals[:, 1:, None] * part
        after, _ = rollout.rollout(self.model, self.data, states[:, : COMMAND.start], smooth.reshape(count, -1, 5))
        return np.concatenate([after[:, TICKS - 1 :: TICKS], goals[:, 1:]], axis=2)

    def run(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """Carry out a plan (n, m, 6) in every state: the states (n, m, columns) on the way."""
        turned = np.arctan2(actions[..., 4], actions[..., 3])
        commands = np.concatenate([actions[..., :3], turned[..., None], actions[..., 5:]], axis=2)
        commands[..., :4] += states[:, None, 1:5]
        return self.follow(states, commands)

    def actions(self, states: np.ndarray, path: np.ndarray) -> np.ndarray:
        """The other way round: the plan (n, m, 6) that leads from every state along its path (n, m, columns)."""
        commands = path[..., COMMAND]
        move, turned = commands[..., :3] - states[:, None, 1:4], commands[..., 3] - states[:, None, 4]
        return np.concatenate([move, np.stack([np.cos(turned), np.sin(turned), commands[..., 4]], axis=-1)], axis=-1)

    def solved(self, states: np.ndarray) -> np.ndarray:
        """Does the nut lie around the peg, and has the robot let go of it?"""
        nut, jaws = states[..., NUT], states[..., 5]
        over = np.linalg.norm(nut[..., :2] - PEG, axis=-1) < 0.012
        return over & (nut[..., 2] < 0.02) & (jaws > 0.6 * OPEN)

    def observe(self, states: np.ndarray) -> np.ndarray:
        """What a policy sees, (n, 23): the hand, the nut, the way from the hand to the handle and from the peg to the nut."""
        yaw, middle, axes = states[:, 4], states[:, 7:10], turn(states[:, 10:14])
        nut_yaw = np.arctan2(axes[:, 1, 0], axes[:, 0, 0])
        way = middle + 0.055 * axes[:, :, 0] - states[:, 1:4]
        ahead = np.cos(yaw) * way[:, 0] + np.sin(yaw) * way[:, 1]
        aside = np.cos(yaw) * way[:, 1] - np.sin(yaw) * way[:, 0]
        angles = np.stack(
            [yaw, nut_yaw, nut_yaw - yaw, 4 * nut_yaw], axis=1
        )  # the last one: along the edges of the peg?
        return np.column_stack(
            [10 * states[:, 1:4], states[:, 5] / OPEN, 10 * middle[:, 2], 20 * way, 20 * ahead, 20 * aside]
            + [20 * (middle[:, :2] - PEG), np.cos(angles), np.sin(angles), axes[:, 2]]
        )
