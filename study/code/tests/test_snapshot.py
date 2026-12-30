"""Snapshots of the simulator round-trip (selfimprove/task.py).

Run a fixed action sequence through the real episode loop (rollout.run_segment), then restore
saved snapshots in a freshly rebuilt scene and run the remaining actions again. Observations and
states must be identical bit for bit.
"""

import numpy as np
from selfimprove import rollout as R
from selfimprove import task
from selfimprove.rollout import Correction

STEPS = 60


class _NoPolicy:
    """Stand-in for runs that only execute a fixed action sequence."""

    last_seed = None

    def reset(self):
        pass

    def queue_length(self):
        return 0

    def clear_queue(self):
        pass


def _actions(env):
    """Random actions for every arm (7 each: 6 for the arm, the 7th opens and closes its gripper)."""
    rng = np.random.RandomState(1)
    actions = rng.uniform(-0.5, 0.5, size=(STEPS, env.action_dimension))
    actions[:, 6::7] = np.sign(actions[:, 6::7])
    return actions


def _run_actions(env, obs, start, actions):
    corr = Correction(kind="actions", steps=len(actions), actions=actions)
    return R.run_segment(
        env, _NoPolicy(), obs, start_step=start, horizon=start + len(actions), stream=0, correction=corr
    )


def test_restore_reproduces_states_and_observations(env):
    np.random.seed(7)
    init = R.sample_initial_state(env)
    actions = _actions(env)
    obs = task.load_scene(env, init.model_xml, init.state, init.aux)
    orig = _run_actions(env, obs, 0, actions)
    assert not orig.success, "pick a seed where the random actions do not solve the task"
    worst_state, worst_obs = 0.0, 0.0
    for t in [0, 1, 20, 30, 45, STEPS - 1]:
        snap = orig.snapshot(t)
        o = task.load_scene(env, init.model_xml, snap.state, snap.aux)
        worst_obs = max(worst_obs, max(float(np.abs(np.asarray(o[k]) - orig.obs[t][k]).max()) for k in o))
        replay = _run_actions(env, o, t, actions[t:])
        worst_state = max(worst_state, float(np.abs(np.array(replay.states) - np.array(orig.states[t:])).max()))
    print(f"\nsnapshot round trip: max observation diff {worst_obs:.2e}, max state diff {worst_state:.2e}")
    assert worst_obs == 0.0
    assert worst_state == 0.0


def test_restoring_only_the_mujoco_state_is_not_enough(env):
    """Documents why snapshots carry the extra state: without it the run diverges."""
    np.random.seed(7)
    init = R.sample_initial_state(env)
    actions = _actions(env)
    obs = task.load_scene(env, init.model_xml, init.state, init.aux)
    orig = _run_actions(env, obs, 0, actions)
    env.reset_to({"model": init.model_xml, "states": orig.states[30]})  # MuJoCo state only
    for a in actions[30:]:
        env.step(a)
    assert np.abs(task.get_state(env) - orig.states[-1]).max() > 1e-3
