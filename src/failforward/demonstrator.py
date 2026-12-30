"""Demonstrations for the nut and the peg: a script that does what a person with a joystick would do.

It goes over the handle, down, closes the jaws, lifts the nut, carries it over the peg, lowers it and lets go. Like a
person it does so a little differently each time: it aims a few millimetres beside the best place, is faster or slower,
and may take the handle from the other side or put the nut on with another edge in front.
"""

from __future__ import annotations

import numpy as np

from .nut import COMMAND, NUT, OPEN, PEG, STEPS, NutWorld, turn

HOVER, DOWN, CLOSE, LIFT, CARRY, LOWER, LET_GO, AWAY = range(8)


def demonstrate(world: NutWorld, states: np.ndarray, seed: int) -> np.ndarray:
    """One demonstration from every state: all its states, (n, STEPS + 1, columns)."""
    rng, count = np.random.default_rng([11, seed]), len(states)
    stage, since = np.zeros(count, int), np.zeros(count, int)
    speed = rng.uniform(0.02, 0.032, count)
    aim, drop = rng.normal(0, 0.0025, (count, 2)), rng.normal(0, 0.0008, (count, 2))
    height, along = rng.uniform(0.06, 0.085, count), rng.normal(0.055, 0.004, count)
    other_side, quarter = rng.random(count) < 0.25, rng.choice([-1, 0, 1], count, p=[0.12, 0.76, 0.12])
    # the jaws fit the handle from two sides: the nearer one, or now and then the other
    axes, yaw = turn(states[:, NUT][:, 3:7]), states[:, 4]
    nut_yaw = np.arctan2(axes[:, 1, 0], axes[:, 0, 0])
    goal_yaw = nut_yaw + np.round((yaw - nut_yaw) / np.pi) * np.pi
    goal_yaw += np.where(other_side, np.where(goal_yaw > yaw, -np.pi, np.pi), 0)
    path = [states]
    for _ in range(STEPS):
        middle, axes = states[:, NUT][:, :3], turn(states[:, NUT][:, 3:7])
        hand, last = states[:, 1:4], states[:, COMMAND]
        handle = middle[:, :2] + along[:, None] * axes[:, :2, 0] + aim
        place = hand[:, :2] + PEG + drop - middle[:, :2]

        target = last.copy()
        target[:, :2] = np.select([(stage <= DOWN)[:, None], ((stage == CARRY) | (stage == LOWER))[:, None]], [handle, place], last[:, :2])  # fmt: skip
        target[:, 2] = np.select([stage == HOVER, stage <= CLOSE, stage <= CARRY, stage == LOWER], [height, 0.004, 0.09, 0.02], 0.11)  # fmt: skip
        target[stage == LET_GO, 2] = last[stage == LET_GO, 2]
        target[:, 3] = np.where((stage >= CLOSE) & (stage <= LIFT), last[:, 3], goal_yaw)
        target[:, 4] = np.where((stage >= CLOSE) & (stage <= LOWER), 0.0, OPEN)

        way = target[:, :2] - last[:, :2]
        command = target.copy()
        command[:, :2] = (
            last[:, :2] + way * np.minimum(1, speed / np.maximum(np.linalg.norm(way, axis=1), 1e-9))[:, None]
        )
        command[:, 2] = last[:, 2] + np.clip(target[:, 2] - last[:, 2], -speed, speed)
        command[:, 3] = last[:, 3] + np.clip(target[:, 3] - last[:, 3], -8 * speed, 8 * speed)
        states = world.follow(states, command[:, None])[:, 0]
        path.append(states)

        # has this part been done?
        since += 1
        hand, off = states[:, 1:4], np.abs(target - states[:, 1:6])
        near = (off[:, :2].max(1) < 0.005) & (off[:, 3] < 0.06)
        done = np.select(
            [
                stage == HOVER,
                stage == DOWN,
                stage == CLOSE,
                stage == LIFT,
                stage == CARRY,
                stage == LOWER,
                stage == LET_GO,
            ],
            [near, hand[:, 2] < 0.007, since >= 4, hand[:, 2] > 0.08, near, states[:, 9] < 0.03, since >= 3],
            False,
        )
        axes = turn(states[:, NUT][:, 3:7])
        nut_yaw = np.arctan2(axes[:, 1, 0], axes[:, 0, 0])
        square = (np.round(nut_yaw / (np.pi / 2)) + quarter) * (np.pi / 2)
        goal_yaw = np.where(done & (stage == LIFT), states[:, 4] + square - nut_yaw, goal_yaw)
        stage, since = stage + done, np.where(done, 0, since)
    return np.stack(path, axis=1)
