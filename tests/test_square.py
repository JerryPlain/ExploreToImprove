"""RoboMimic's Square: the same number is the same scene, and a saved moment goes on exactly as if nothing had happened."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from explore_to_improve.attempts import go_on
from explore_to_improve.policy import train
from explore_to_improve.practice import cut
from explore_to_improve.square import COMMAND, HAND, NUT, SquareWorld

EPISODES = json.loads((Path(__file__).parent / "data/episodes.json").read_text())  # solved by a policy of this package
DEMONSTRATIONS = os.environ.get("SQUARE_DEMONSTRATIONS", "low_dim_v141.hdf5")


@pytest.fixture(scope="module")
def world():
    world = SquareWorld(2)
    yield world
    world.close()


@pytest.fixture(scope="module")
def solved_paths(world):
    """The recorded commands, carried out again from the first moment of their scenes."""
    paths = []
    for episode in EPISODES[:2]:
        start, commands = world.scenes(episode["scene"], 1), np.array(episode["commands"])
        path = np.repeat(start[:, None], len(commands), axis=1)
        path[0, :, COMMAND] = commands
        paths.append(np.concatenate([start, world.run(start, world.actions(start, path))[0]]))
    return paths


def test_a_number_is_always_the_same_scene(world):
    assert np.array_equal(world.scenes(5, 3), world.scenes(3, 5)[2:])
    assert len(np.unique(world.scenes(0, 12)[:, NUT], axis=0)) == 12


def test_the_nut_drops_onto_the_table_and_then_nothing_moves(world):
    states = world.scenes(0, 4)
    path = world.run(states, world.actions(states, np.repeat(states[:, None], 20, axis=1)))
    assert np.abs(path[:, -1, NUT][:, :2] - states[:, NUT][:, :2]).max() < 1e-3
    assert np.abs(path[:, -1, NUT][:, :3] - path[:, 9, NUT][:, :3]).max() < 1e-3
    assert np.abs(path[:, -1, HAND] - states[:, HAND]).max() < 5e-3
    assert not world.solved(path).any()


def test_solved_means_that_the_nut_lies_around_the_peg(world, solved_paths):
    for path in solved_paths:
        won = world.solved(path)
        assert not won[:40].any() and won[-1]
        last = path[-1].copy()
        assert np.abs(last[NUT][:2] - world.peg[:2]).max() < 0.03
        last[HAND] = last[NUT][:3]  # the hand is still in the middle of the nut
        assert not world.solved(last)


def test_plans_and_paths_say_the_same(world, solved_paths):
    before, path = solved_paths[0][None, 10], solved_paths[0][None, 11:21]
    assert np.allclose(world.run(before, world.actions(before, path)), path, atol=1e-6)


def test_a_saved_moment_goes_on_as_if_nothing_had_happened(world, solved_paths):
    """One attempt in one piece, and once more in pieces of ten steps, each in whatever process is free."""
    path = solved_paths[1]
    policy = train(world, [cut(world, path)], seed=0, epochs=20)
    world.steps = 80
    states, rows = world.scenes(0, 4), np.arange(4)
    noise = np.random.default_rng(3).standard_normal((4, 8, policy.size))
    paths, done = go_on(world, policy, states, 0, noise)
    moments = 1 + 2 * rows
    again, done_again = go_on(world, policy, paths[rows, moments * world.chunk], moments, noise)
    for one, other, moment in zip(paths, again, moments):
        assert np.array_equal(one[moment * world.chunk :], other[moment * world.chunk :])
    assert np.array_equal(done, done_again)
    world.steps = SquareWorld.steps


@pytest.mark.skipif(not Path(DEMONSTRATIONS).exists(), reason="needs RoboMimic's low_dim_v141.hdf5")
def test_robomimic_s_demonstrations_become_paths(world):
    import h5py

    with h5py.File(DEMONSTRATIONS) as file:
        states, actions, hand = (file[f"data/demo_0/{name}"][()] for name in ("states", "actions", "obs/robot0_eef_pos"))  # fmt: skip
    path = world.recorded(states, actions)
    assert np.allclose(path[:-1, HAND], hand, atol=1e-6)
    assert world.solved(path).any()
    again = world.run(path[:1], world.actions(path[:1], path[None, 1:]))[0]
    assert world.solved(again).any(), "the same commands solve the scene here, too"
