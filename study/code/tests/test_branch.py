"""Going back (selfimprove/branch.py): exact replay, identical observations, hand-back, repeatable exploration.

Replay: branching from a saved state with no correction and the original seed stream must reproduce the
original episode bit for bit, from t = 0 and from later chunk boundaries.
Observations: what the policy sees after a restore is exactly what it saw in the original run.
Hand-back: after a correction, the policy's planned actions are discarded and it predicts a fresh chunk; a
branch never runs past the episode's end.
Exploration: the same seed stream, or a stored latent noise, explores the same way again.
"""

import numpy as np
import pytest
from selfimprove import branch as B
from selfimprove.rollout import Correction

from tests.conftest import TEST_HORIZON

ACTION_TOL = 0.0  # replay must be bit-identical: same full snapshot, same seeds, deterministic kernels


def _replay_diff(ep, br, t):
    n = min(len(br.segment.actions), ep.segment.cost - t)
    da = np.abs(np.array(ep.segment.actions[t : t + n]) - np.array(br.segment.actions[:n])).max()
    return n, float(da)


@pytest.mark.parametrize("t", [0, 20, 60, 100])
def test_branch_without_correction_replays_episode(policy_env, policy, episodes, t):
    for ep in episodes:
        if t >= ep.segment.cost:
            continue
        br = B.run_branch(policy_env, policy, ep.model_xml, ep.segment.snapshot(t), TEST_HORIZON, stream=ep.seed)
        n, da = _replay_diff(ep, br, t)
        assert len(br.segment.actions) == ep.segment.cost - t, "replayed branch has a different length"
        assert br.success == ep.success
        assert da <= ACTION_TOL, f"replay from step {t} differs by {da:.2e}"
        sd = np.abs(np.array(ep.segment.states[t : t + n + 1]) - np.array(br.segment.states[: n + 1])).max()
        assert sd == 0.0, f"replayed states from step {t} differ by {sd:.2e}"


def test_observations_after_restore_match_original(policy_env, policy, episodes):
    from selfimprove import task

    for ep in episodes:
        for t in range(0, ep.segment.cost, 20):
            snap = ep.segment.snapshot(t)
            obs = task.storable(task.load_scene(policy_env, ep.model_xml, snap.state, snap.aux))
            for k, v in ep.segment.obs[t - ep.segment.start_step].items():
                assert np.array_equal(obs[k], v), f"observation {k} differs at step {t}"


def test_handback_clears_queue_and_predicts_fresh_chunk(policy_env, policy, episodes):
    ep = episodes[0]
    t, H = 20, 7  # a correction that ends in the middle of a chunk
    corr = Correction(kind="resample", steps=H, stream=(ep.seed, 99))
    br = B.run_branch(
        policy_env, policy, ep.model_xml, ep.segment.snapshot(t), TEST_HORIZON, stream=ep.seed, correction=corr
    )
    seg = br.segment
    if seg.cost <= H:
        pytest.skip("branch succeeded during the correction")
    assert seg.actors[:H] == ["correction"] * H
    assert seg.actors[H] == "policy"
    assert seg.queue_at_handback == 20 - H, "the correction's chunk should still have planned actions"
    assert seg.seeds[H] is not None, "the policy must predict a fresh chunk right after hand-back"


def test_branch_respects_remaining_horizon(policy_env, policy, episodes):
    ep = episodes[0]
    t = 40
    if t >= ep.segment.cost:
        pytest.skip("episode too short")
    short = t + 25
    corr = Correction(kind="resample", steps=20, stream=(ep.seed, 7))
    br = B.run_branch(policy_env, policy, ep.model_xml, ep.segment.snapshot(t), short, stream=ep.seed, correction=corr)
    assert br.segment.end_step <= short
    assert br.cost <= short - t


def test_different_seed_gives_a_different_branch(policy_env, policy, episodes):
    ep = episodes[0]
    t = 20
    if t >= ep.segment.cost:
        pytest.skip("episode too short")
    corr = Correction(kind="resample", steps=20, stream=(ep.seed, 12345))
    br = B.run_branch(
        policy_env, policy, ep.model_xml, ep.segment.snapshot(t), TEST_HORIZON, stream=ep.seed, correction=corr
    )
    n, da = _replay_diff(ep, br, t)
    assert da > ACTION_TOL, "a new seed stream should change the sampled actions"


def test_soe_exploration_replays_and_changes_actions(policy_env, policy, episodes):
    ep = episodes[0]
    t = 20
    if t >= ep.segment.cost:
        pytest.skip("episode too short")
    if policy.model.latent_dim == 0:
        pytest.skip("the policy has no exploration path")
    stream = (ep.seed, 7)
    runs = [
        B.run_branch(
            policy_env,
            policy,
            ep.model_xml,
            ep.segment.snapshot(t),
            TEST_HORIZON,
            stream=stream,
            correction=Correction(kind=kind, steps=20, stream=stream, scale=scale),
        )
        for kind, scale in (("soe", 2.0), ("soe", 2.0), ("resample", None))
    ]
    explored, again, plain = (np.array(r.segment.actions[:20]) for r in runs)
    assert np.array_equal(explored, again), "the same seed stream must explore the same way"
    assert np.abs(explored - plain).max() > 0, "exploration must change the actions"
    # the SOE noise of the exploring chunk is recorded once, at its first step, and nowhere else
    eps = runs[0].segment.eps
    assert eps[0] is not None and eps[0].shape == (policy.model.latent_dim,)
    assert all(e is None for e in eps[1:]), "only the first chunk explores"
    assert np.array_equal(eps[0], runs[1].segment.eps[0])
    assert all(e is None for e in runs[2].segment.eps)


def test_stored_soe_noise_replays_its_branch(policy_env, policy, episodes):
    """An soe correction given the recorded eps and the same seed stream is the same branch; with another
    seed stream it explores in the same direction with new diffusion noise."""
    ep = episodes[0]
    t = 20
    if t >= ep.segment.cost:
        pytest.skip("episode too short")
    if policy.model.latent_dim == 0:
        pytest.skip("the policy has no exploration path")
    stream = (ep.seed, 7)
    snap = ep.segment.snapshot(t)
    first = B.run_branch(
        policy_env,
        policy,
        ep.model_xml,
        snap,
        TEST_HORIZON,
        stream=stream,
        correction=Correction(kind="soe", steps=20, stream=stream, scale=2.0),
    )
    eps = first.segment.eps[0]
    again = B.run_branch(
        policy_env,
        policy,
        ep.model_xml,
        snap,
        TEST_HORIZON,
        stream=stream,
        correction=Correction(kind="soe", steps=20, stream=stream, scale=2.0, eps=eps),
    )
    assert np.array_equal(np.array(again.segment.actions), np.array(first.segment.actions))
    assert np.array_equal(np.array(again.segment.states), np.array(first.segment.states))
    other = (ep.seed, 8)
    moved = B.run_branch(
        policy_env,
        policy,
        ep.model_xml,
        snap,
        TEST_HORIZON,
        stream=other,
        correction=Correction(kind="soe", steps=20, stream=other, scale=2.0, eps=eps),
    )
    assert np.array_equal(moved.segment.eps[0], eps)
    assert np.abs(np.array(moved.segment.actions[:20]) - np.array(first.segment.actions[:20])).max() > 0
    with pytest.raises(ValueError):
        Correction(kind="resample", steps=20, stream=stream, eps=eps)


def test_replayed_chunk_reproduces_its_branch(policy_env, policy, episodes):
    """Replaying a branch's recorded first chunk (absolute actions as the policy gave them), then handing
    back with the same seed stream, is the same branch."""
    ep = episodes[0]
    t = 20
    if t >= ep.segment.cost:
        pytest.skip("episode too short")
    if policy.model.latent_dim == 0:
        pytest.skip("the policy has no exploration path")
    stream = (ep.seed, 9)
    snap = ep.segment.snapshot(t)
    first = B.run_branch(
        policy_env,
        policy,
        ep.model_xml,
        snap,
        TEST_HORIZON,
        stream=stream,
        correction=Correction(kind="soe", steps=20, stream=stream, scale=2.0),
    )
    chunk = np.array(first.segment.actions[:20])
    replayed = B.run_branch(
        policy_env,
        policy,
        ep.model_xml,
        snap,
        TEST_HORIZON,
        stream=stream,
        correction=Correction(kind="replay", steps=20, actions=chunk),
    )
    assert np.array_equal(np.array(replayed.segment.actions), np.array(first.segment.actions))
    assert np.array_equal(np.array(replayed.segment.states), np.array(first.segment.states))
    assert all(a == "correction" for a in replayed.segment.actors[:20])
