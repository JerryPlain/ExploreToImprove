import numpy as np
import pytest

from failforward.attempts import go_on
from failforward.demonstrator import demonstrate
from failforward.nut import COMMAND, NUT, PEG, STEPS, NutWorld
from failforward.policy import lessons, train
from failforward.practice import AFTER, cut, spread, try_again
from failforward.rescue import look_back, nearest_elsewhere

CHUNKS = STEPS // NutWorld.chunk


@pytest.fixture(scope="module")
def world():
    return NutWorld(threads=2)


@pytest.fixture(scope="module")
def shown(world):
    paths = demonstrate(world, world.scenes(10_000, 24), seed=0)
    assert world.solved(paths).any(axis=1).mean() > 0.9
    return paths[world.solved(paths).any(axis=1)]


@pytest.fixture(scope="module")
def policy(world, shown):
    return train(world, [cut(world, path) for path in shown], seed=0, epochs=80)


class Copycat:
    """Does what was shown at the most similar moment. Good for the scenes that were shown, and for no others."""

    size = 1

    def __init__(self, world, episodes):
        self.known, self.done = lessons(world, episodes)

    def plan(self, seen, noise):
        return self.done[[np.abs(self.known - look).max(axis=1).argmin() for look in seen]]


def test_a_number_is_always_the_same_scene(world):
    assert np.array_equal(world.scenes(5, 3), world.scenes(3, 5)[2:])
    assert len(np.unique(world.scenes(0, 50)[:, NUT], axis=0)) == 50


def test_nothing_moves_by_itself(world):
    states = world.scenes(0, 20)
    after = world.follow(states, np.repeat(states[:, None, COMMAND], 20, axis=1))[:, -1]
    assert np.abs(after[:, NUT] - states[:, NUT]).max() < 5e-4
    assert not world.solved(after).any()


def test_solved_means_that_the_nut_lies_around_the_peg(world, shown):
    first = shown[np.arange(len(shown)), world.solved(shown).argmax(axis=1)]
    assert np.abs(first[:, 7:9] - PEG).max() < 0.012
    held = first.copy()
    held[:, 5] = 0  # the jaws are still closed
    assert not world.solved(held).any()


def test_plans_and_paths_say_the_same(world, shown):
    before, path = shown[:, 10], shown[:, 11:16]
    assert np.allclose(world.run(before, world.actions(before, path)), path, atol=1e-9)


def test_a_saved_moment_goes_on_as_if_nothing_had_happened(world, policy):
    states, rows = world.scenes(0, 12), np.arange(12)
    noise = np.random.default_rng(3).standard_normal((12, CHUNKS, policy.size))
    paths, done = go_on(world, policy, states, 0, noise)
    moments = rows % 5
    again, done_again = go_on(world, policy, paths[rows, moments * world.chunk], moments, noise)
    for path, other, moment in zip(paths, again, moments):
        assert np.array_equal(path[moment * world.chunk :], other[moment * world.chunk :])
    assert np.array_equal(done, done_again)


def test_the_first_plan_can_be_given(world, policy):
    states = world.scenes(0, 4)
    noise = np.random.default_rng(3).standard_normal((4, CHUNKS, policy.size))
    own = policy.plan(world.observe(states), noise[:, 0])
    assert np.array_equal(go_on(world, policy, states, 0, noise)[0], go_on(world, policy, states, 0, noise, own)[0])
    other = go_on(world, policy, states, 0, noise, own[::-1])[0]
    assert np.array_equal(other[:, 1 : world.chunk + 1], world.run(states, own[::-1]))


def test_other_noise_gives_another_plan(world, policy):
    seen = world.observe(np.repeat(world.scenes(0, 1), 2, axis=0))
    noise = np.random.default_rng(0).standard_normal((2, policy.size))
    plans = policy.plan(seen, noise)
    assert plans.shape == (2, world.chunk, 6)
    assert np.abs(plans[0] - plans[1]).max() > 1e-4
    assert np.array_equal(plans[0], policy.plan(seen, noise[[1, 0]])[1])
    assert spread(world, policy, world.scenes(0, 5)) > 0


def test_lessons_are_every_moment_with_what_came_next(world, shown):
    seen, done = lessons(world, [shown[0][:21], shown[1][:31]])
    assert len(seen) == len(done) == 20 + 30
    assert np.allclose(done[3], world.actions(shown[0][3:4], shown[0][4:9][None])[0])
    assert np.allclose(done[19][1:], done[19][0], atol=1e-9), "after the end, the last action goes on"


def test_trying_again_keeps_the_first_success(world, shown):
    copycat = Copycat(world, [cut(world, path) for path in shown[:5]])
    states = np.concatenate([shown[:5, 0], world.scenes(0, 3)])
    kept, used = try_again(world, copycat, states, tries=2, rng=np.random.default_rng(0))
    assert (used[:5] == 1).all()
    assert sorted(kept) == np.flatnonzero(used).tolist()
    for path in kept.values():
        assert world.solved(path).argmax() == len(path) - 1 - AFTER


def test_looking_back_finds_the_way_out_and_keeps_its_plan(world, shown):
    copycat = Copycat(world, [cut(world, path) for path in shown[:3]])
    found = look_back(world, copycat, shown[:3], tries=2, seed=0)
    assert found.success.shape == (3, CHUNKS, 2)
    assert (found.chance[:, 0] == 1).all()
    saved = found.success.any(axis=2)
    assert np.array_equal(saved, ~np.isnan(found.plan).any(axis=(2, 3)))
    assert np.allclose(found.plan[:, 0], copycat.plan(world.observe(shown[:3, 0]), None))
    assert (found.last_way_out() >= 0).all()
    assert (found.last_way_out(least=1.1) == -1).all()


def test_the_nearest_moment_comes_from_another_episode(policy):
    seen = np.zeros((4, len(policy.seen[0]))) + np.array([[0.0], [0.1], [5.0], [5.2]])
    other, distance = nearest_elsewhere(policy, seen, np.array([0, 0, 1, 2]))
    assert other.tolist() == [2, 2, 3, 2]
    assert (np.diff(distance[[2, 1, 0]]) > 0).all()
