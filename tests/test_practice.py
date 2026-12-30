"""Trying again, looking back, learning and exploring, in the smallest world there can be."""

import numpy as np
import pytest

from explore_to_improve.attempts import go_on
from explore_to_improve.explore import Briefly, learn_to_explore
from explore_to_improve.policy import lessons, train
from explore_to_improve.practice import AFTER, cut, spread, try_again
from explore_to_improve.rescue import look_back, nearest_elsewhere, point_of_no_return


class Putting:
    """A ball on a lawn has to get into the hole. A state is where it lies, and an action moves it."""

    steps, chunk = 24, 4
    hole = np.array([1.0, 0.0])

    def scenes(self, first, count):
        return np.stack([np.random.default_rng(n).uniform([-1, -1], [0, 1]) for n in range(first, first + count)])

    def observe(self, states):
        return np.concatenate([states, self.hole - states], axis=1)

    def run(self, states, plans):
        return states[:, None] + np.cumsum(plans, axis=1)

    def actions(self, states, path):
        return np.diff(np.concatenate([states[:, None], path], axis=1), axis=1)

    def solved(self, states):
        return np.linalg.norm(states - self.hole, axis=-1) < 0.05


class Player:
    """Aims at the hole. Its random numbers move the aim, so it misses often, and hits when it tries again."""

    size = 2

    def __init__(self, tremble=0.05):
        self.tremble = tremble

    def plan(self, seen, noise):
        return np.repeat((seen[:, None, 2:] + self.tremble * noise[:, None]) / 8, 4, axis=1)


@pytest.fixture(scope="module")
def world():
    return Putting()


@pytest.fixture(scope="module")
def shown(world):
    kept, _ = try_again(world, Player(0), world.scenes(100, 30), 1, np.random.default_rng(0))
    assert len(kept) == 30
    return list(kept.values())


@pytest.fixture(scope="module")
def policy(world, shown):
    return train(world, shown, seed=0, epochs=150)


def test_going_on_from_a_moment_gives_the_same_end(world):
    states, rows = world.scenes(0, 12), np.arange(12)
    noise = np.random.default_rng(3).standard_normal((12, 6, 2))
    paths, done = go_on(world, Player(), states, 0, noise)
    moments = rows % 5
    again, done_again = go_on(world, Player(), paths[rows, moments * world.chunk], moments, noise)
    for path, other, moment in zip(paths, again, moments):
        assert np.array_equal(path[moment * world.chunk :], other[moment * world.chunk :])
    assert np.array_equal(done, done_again) and 0 < done.sum() < 12


def test_the_first_plan_can_be_given(world):
    states, noise = world.scenes(0, 4), np.random.default_rng(3).standard_normal((4, 6, 2))
    own = Player().plan(world.observe(states), noise[:, 0])
    assert np.array_equal(go_on(world, Player(), states, 0, noise)[0], go_on(world, Player(), states, 0, noise, own)[0])
    other = go_on(world, Player(), states, 0, noise, own[::-1])[0]
    assert np.array_equal(other[:, 1:5], world.run(states, own[::-1]))


def test_trying_again_keeps_the_first_success(world):
    kept, used = try_again(world, Player(), world.scenes(0, 40), tries=5, rng=np.random.default_rng(0))
    assert sorted(kept) == np.flatnonzero(used).tolist()
    assert used.max() > 1 and (used == 1).any()
    for path in kept.values():
        assert world.solved(path).argmax() >= len(path) - 1 - AFTER


def test_an_episode_ends_soon_after_its_success(world):
    path = np.linspace([0.0, 0.0], [1.0, 0.0], 11)
    assert np.array_equal(
        cut(world, np.concatenate([path, np.ones((30, 2))])), np.concatenate([path, np.ones((AFTER, 2))])
    )


def test_the_spread_says_how_different_the_plans_are(world):
    class Shifted(Player):
        """Its hand has three directions, and every plan is moved as a whole."""

        def plan(self, seen, noise):
            return np.repeat(self.tremble * noise[:, None, :1], 4, axis=1) * np.ones(3)

    calm, wild = (spread(world, Shifted(tremble), world.scenes(0, 200), plans=50) for tremble in (0.001, 0.003))
    assert np.isclose(wild, 3 * calm)
    assert np.isclose(calm, 1.0, rtol=0.05)  # millimetres


def test_lessons_are_every_moment_with_what_came_next(world, shown):
    seen, done = lessons(world, [shown[0][:10], shown[1][:15]])
    assert len(seen) == len(done) == 9 + 14
    assert np.allclose(done[3], world.actions(shown[0][3:4], shown[0][4:8][None])[0])


def test_a_policy_learns_what_was_shown(world, policy):
    _, done = go_on(world, policy, world.scenes(500, 50), 0, np.random.default_rng(0))
    assert done.mean() > 0.8


def test_other_random_numbers_give_another_plan(world, policy):
    seen = world.observe(np.repeat(world.scenes(0, 1), 2, axis=0))
    noise = np.random.default_rng(0).standard_normal((2, policy.size))
    plans = policy.plan(seen, noise)
    assert plans.shape == (2, world.chunk, 2)
    assert np.abs(plans[0] - plans[1]).max() > 1e-4
    assert np.array_equal(plans[0], policy.plan(seen, noise[[1, 0]])[1])


def test_exploring_changes_the_plans_and_leaves_the_policy_alone(world, shown, policy):
    seen, noise = world.observe(world.scenes(0, 10)), np.random.default_rng(1).standard_normal((10, policy.size))
    before = policy.plan(seen, noise)
    explorer = learn_to_explore(world, policy, shown, seed=0, epochs=100)
    assert np.array_equal(before, policy.plan(seen, noise))
    assert explorer.size == policy.size + 16
    here, there = (np.concatenate([noise, np.full((10, 16), step)], axis=1) for step in (0.0, 1.0))
    apart = []
    for explorer.alpha in (0, 1, 2):
        apart.append(np.abs(explorer.plan(seen, here) - explorer.plan(seen, there)).max())
    assert apart[0] == 0 < apart[1] < apart[2]


def test_only_the_first_plans_are_changed(world, shown, policy):
    explorer = learn_to_explore(world, policy, shown, seed=0, epochs=10)
    seen, noise = world.observe(world.scenes(0, 10)), np.random.default_rng(1).standard_normal((10, explorer.size))
    alone = policy.plan(seen, noise[:, : policy.size])
    briefly = Briefly(explorer, plans=2)
    changed = [np.array_equal(briefly.plan(seen, noise), explorer.plan(seen, noise)) for _ in range(2)]
    assert changed == [True, True] and not np.array_equal(explorer.plan(seen, noise), alone)
    assert np.array_equal(briefly.plan(seen, noise), alone)


def test_the_point_of_no_return_is_where_the_last_way_out_closes():
    worked = np.array([[5, 6, 1, 3, 0, 1, 0], [1, 0, 1, 0, 0, 0, 0], [4, 4, 4, 4, 4, 4, 4]])
    assert point_of_no_return(worked, least=2).tolist() == [4, 0, 7]


def test_looking_back_finds_the_way_out_and_keeps_its_plan(world):
    paths, done = go_on(world, Player(), world.scenes(0, 30), 0, np.random.default_rng(0))
    found = look_back(world, Player(), paths[~done], tries=20, seed=0)
    assert found.success.shape == ((~done).sum(), 6, 20)
    assert np.array_equal(found.success.any(axis=2), ~np.isnan(found.plan).any(axis=(2, 3)))
    assert (found.last_way_out(0.01) >= found.last_way_out(0.5)).all()
    assert (found.last_way_out(1.1) == -1).all()


def test_the_nearest_moment_comes_from_another_episode(policy):
    seen = np.zeros((4, len(policy.seen[0]))) + np.array([[0.0], [0.1], [5.0], [5.2]])
    other, distance = nearest_elsewhere(policy, seen, np.array([0, 0, 1, 2]))
    assert other.tolist() == [2, 2, 3, 2]
    assert (np.diff(distance[[2, 1, 0]]) > 0).all()
