"""Many episodes at once (selfimprove/vec_rollout.py) record what one episode at a time does.

A fake environment (no simulator) and a small policy: the batched run must give every episode the
same seeds, candidates and choices as acting one step at a time with policy.ChunkPolicy and the
selectors, and the same actions up to floating point (batched arithmetic is not bit-identical).
"""

import numpy as np
import torch
from selfimprove import actions as A
from selfimprove import vec_rollout as V
from selfimprove import verifier
from selfimprove.policy import ChunkPolicy, build_model
from selfimprove.rollout import InitialState

from tests.test_policy import DP_POLICY

HORIZON = 14


class FakeEnv:
    """Moves a point by the commanded position; images drawn from it; success past x = 0.4."""

    def load(self, init):
        self.x = np.array(init.state, dtype=np.float64)
        return self._obs(), self.x.copy(), {}

    def step(self, env_action):
        self.x = self.x + 0.05 * np.tanh(np.asarray(env_action)[:3])
        return self._obs(), bool(self.x[0] > 0.4), self.x.copy(), {}

    def _obs(self):
        image = np.clip(np.outer(np.arange(20) / 20.0, np.ones(20))[..., None] * (0.5 + self.x), 0, 1)
        return {"cam_image": np.round(image * 255).astype(np.uint8), "robot0_eef_pos": self.x.copy()}


class FirstTargetScorer:
    def score(self, cond, targets, steps):
        return np.asarray(targets).reshape(len(targets), -1)[:, 0]


def one_at_a_time(model, job):
    """The episode as rollout.run_segment acts it, one step at a time."""
    env, policy = FakeEnv(), ChunkPolicy(model, DP_POLICY, torch.device("cpu"))
    obs, _, _ = env.load(job.init)
    out = {"seeds": [], "chosen": [], "actions": []}
    for step in range(job.horizon):
        predicts = policy.queue_length() == 0
        chosen = job.selector(policy, V._policy_obs(obs), step, job.seed) if predicts and job.selector else None
        action = policy.act(V._policy_obs(obs), step, job.seed, job.explore, job.scale)
        out["seeds"].append(policy.last_seed if predicts else None)
        out["chosen"].append(chosen and {k: chosen[k] for k in ("kind", "candidate")})
        out["actions"].append(np.asarray(action))
        obs, success, _, _ = env.step(A.to_env_action(action))
        if success:
            break
    return out


def test_batched_episodes_record_what_one_at_a_time_does():
    torch.manual_seed(0)
    model = build_model(DP_POLICY).eval()
    kinds = [
        dict(),
        dict(explore="soe", scale=2.0),
        dict(explore="sime", scale=0.5),
        dict(selector=verifier.CoinFlip(2.0)),
        dict(selector=verifier.Periodic(2.0, 16)),
        dict(selector=verifier.Selector(FirstTargetScorer(), "mixed", 2.0)),
    ]
    inits = [InitialState(model_xml="", state=np.array([0.1 * i, 0.2, -0.1 * i]), aux={}) for i in range(len(kinds))]
    jobs = [V.Job(key=i, init=inits[i], seed=(7, i), horizon=HORIZON, **kinds[i]) for i in range(len(kinds))]
    for slots in (1, 3):
        with V.EnvPool(slots, FakeEnv) as pool:
            got = {
                key: ep
                for key, ep, _ in V.run_episodes(pool, model, DP_POLICY, torch.device("cpu"), jobs, candidates=10)
            }
        for job in jobs:
            ref, seg = one_at_a_time(model, job), got[job.key].segment
            assert seg.seeds == ref["seeds"]
            assert [c and {k: c[k] for k in ("kind", "candidate")} for c in seg.chosen] == ref["chosen"]
            assert len(seg.actions) == len(ref["actions"]) and len(seg.states) == len(seg.actions) + 1
            assert np.allclose(np.array(seg.actions), np.array(ref["actions"]), atol=1e-4)
            assert seg.actors[0] == ("correction" if job.explore else "policy")


def test_episode_continued_from_a_saved_state_goes_on_as_the_original():
    """From the state at a step where the policy predicts, with the observations before it as history
    and the same seed stream, the batched run repeats the rest of the episode."""
    torch.manual_seed(0)
    model = build_model(DP_POLICY).eval()
    job = V.Job(
        key="full",
        init=InitialState(model_xml="", state=np.array([0.0, 0.2, -0.1]), aux={}),
        seed=(7, 0),
        horizon=HORIZON,
        selector=verifier.Selector(FirstTargetScorer(), "plain10", None),
    )
    with V.EnvPool(1, FakeEnv) as pool:
        full = next(V.run_episodes(pool, model, DP_POLICY, torch.device("cpu"), [job], candidates=10))[1].segment
    t = [s for s, seed in enumerate(full.seeds) if seed is not None][1]
    rest = V.Job(
        key="rest",
        init=InitialState(model_xml="", state=full.states[t], aux={}),
        seed=job.seed,
        horizon=HORIZON,
        selector=job.selector,
        start_step=t,
        history=full.obs[:t],
    )
    without = V.Job(**{**rest.__dict__, "key": "without", "history": []})
    with V.EnvPool(2, FakeEnv) as pool:
        got = {
            key: ep.segment
            for key, ep, _ in V.run_episodes(
                pool, model, DP_POLICY, torch.device("cpu"), [rest, without], candidates=10
            )
        }
    seg = got["rest"]
    assert seg.start_step == t and seg.end_step == full.end_step
    assert seg.seeds == full.seeds[t:]
    assert [c and c["candidate"] for c in seg.chosen] == [c and c["candidate"] for c in full.chosen[t:]]
    assert np.allclose(np.array(seg.actions), np.array(full.actions[t:]), atol=1e-4)
    assert not np.allclose(got["without"].targets[0], full.targets[t], atol=1e-4)  # the history matters
