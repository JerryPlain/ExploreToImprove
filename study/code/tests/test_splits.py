"""Fixed initial states, the objects in use, and the first robot contact (selfimprove/splits.py, task.py).

An initial state must depend only on ``(split_id, index)``, not on what was drawn before, and
different splits must not share states; the objects that make initial states differ are found;
a demonstration first touches its object after the start.
"""

import h5py
import numpy as np
from selfimprove import splits, task
from selfimprove.config import ROOT


def test_initial_states_depend_only_on_split_and_index(env):
    a = splits.draw(env, 0, 3)
    splits.draw(env, 1, 7)
    b = splits.draw(env, 0, 3)
    c = splits.draw(env, 1, 3)
    assert np.array_equal(a.state, b.state)
    assert a.model_xml == b.model_xml
    for ra, rb in zip(a.aux["controller"], b.aux["controller"]):
        assert all(np.array_equal(ra[k], rb[k]) for k in ra)
    assert not np.array_equal(a.state, c.state)


def test_first_robot_contact_on_a_demonstration(cfg, env):
    """A demonstration grasps its object: the first contact is after the start and before the end."""
    with h5py.File(cfg["task"]["dataset"], "r") as f:
        demo = f["data"]["demo_0"]
        states = demo["states"][()]
        task.load_scene(env, demo.attrs["model_file"], states[0])
        first = task.first_robot_contact(env, states)
    assert first is not None and 0 < first < len(states) - 1
    assert task.first_robot_contact(env, states[:first]) is None


def test_objects_are_what_differs_between_initial_states(env):
    """In `Square` and `Transport` objects are placed at random; the same ones are in use every time."""
    splits.draw(env, 0, 0)
    a = task.object_poses(env)
    splits.draw(env, 0, 1)
    b = task.object_poses(env)
    assert a and set(a) == set(b)
    assert any(not np.array_equal(a[k], b[k]) for k in a)


def test_other_repeats_give_other_seeds_for_the_same_states():
    """The test scenes are sorted into easy and hard ones by repeats 5-9 and policies are compared on repeats
    0-4, so the two sets of episodes must not share a seed; repeat 0 keeps the usual episode's seed."""
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from rollout import episode_seed

    compare = {episode_seed(2, i, r) for i in range(200) for r in range(0, 5)}
    classify = {episode_seed(2, i, r) for i in range(200) for r in range(5, 10)}
    assert len(compare) == len(classify) == 1000 and not {s for s, _ in compare} & {s for s, _ in classify}
    assert episode_seed(2, 7, 0) == ((2, 7), "0007.pkl") and episode_seed(2, 7, 6) == ((2, 7, 6), "0007_r6.pkl")
