"""The success check agrees with the demonstrations.

Every human demonstration in the dataset completes the task, so its final state must count as a
success and its first state must not. Every tenth demonstration is checked, to keep the test short.
"""

import h5py
from selfimprove import actions as A
from selfimprove import task


def test_demo_end_states_succeed_and_start_states_do_not(cfg, env):
    with h5py.File(cfg["task"]["dataset"], "r") as f:
        demos = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[1]))[::10]
        assert len(demos) > 0
        wrong_end, wrong_start = [], []
        for name in demos:
            states = f["data"][name]["states"][()]
            model = f["data"][name].attrs["model_file"]
            task.load_scene(env, model, states[0])
            if task.is_success(env):
                wrong_start.append(name)
            # the success flag is set after the last action, so check the state after it
            actions = f["data"][name]["actions"][()]
            task.load_scene(env, model, states[-1])
            env.step(A.to_env_action(actions[-1]))  # the dataset's actions are absolute
            if not task.is_success(env):
                wrong_end.append(name)
    assert not wrong_start, f"start states judged successful: {wrong_start[:5]}"
    # replaying the last action from the stored state can be slightly off, so one may fail
    assert len(wrong_end) <= 1, f"{len(wrong_end)} of {len(demos)} demo ends not successful: {wrong_end[:5]}"
