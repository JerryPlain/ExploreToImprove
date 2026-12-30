"""Many episodes at once: environments in worker processes stepping together, the policy once in
this process, every chunk of a step predicted in one batch.

One chunk prediction (100 DDPM steps) takes about as long for 64 rows as for one, so workers.py, where
every worker holds the policy and predicts one row at a time, leaves the GPU mostly waiting, and a
selector's 10 candidates cost 10 predictions. Here each worker only simulates and renders; at every
step the observations of the episodes that need a new chunk (and all their candidates) go into one
call of policy.predict_many. Episodes are recorded exactly as rollout.run_episode records them (same
Segment, same seed streams, same selectors), for episodes from an initial state: the policy alone,
exploring (SOE, SIME) for the whole episode, or with a selector (verifier.Selector, CoinFlip); or from a
saved state of an episode, with the observations before it as the policy's history (``Job.start_step``,
``Job.history``). Corrections stay with rollout.py.

A run is reproducible bit for bit given its jobs and number of slots; one episode run in another
batch gets the same chunks only up to floating point (about 1e-6), which contact can amplify.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from dataclasses import dataclass, field

import numpy as np

from selfimprove import actions as A
from selfimprove import task
from selfimprove.policy import ChunkPolicy, predict_many
from selfimprove.rollout import Episode, Segment
from selfimprove.verifier import CANDIDATE, _base
from selfimprove.workers import memory_mb

ENV_MB = 2500  # resident memory of one environment worker (simulator and renderer, no policy)
MEMORY_SHARE = 0.6  # the rest for this process: the policy and the episodes being recorded


class TaskEnv:
    """A worker's environment: the task with camera images and absolute actions. Observations are
    returned as the datasets store them (task.storable, exact), states before each step."""

    def __init__(self, cfg):
        self.env = task.make_env(cfg["task"]["dataset"], cfg["policy"]["obs"], absolute=True)

    def load(self, init):
        obs = task.load_scene(self.env, init.model_xml, init.state, init.aux)
        return task.storable(obs), task.get_state(self.env), task.get_aux(self.env)

    def step(self, env_action):
        self.env.step(env_action)
        obs = task.observe(self.env)
        return task.storable(obs), task.is_success(self.env), task.get_state(self.env), task.get_aux(self.env)


def _serve(conn, factory, args):
    import torch

    torch.set_num_threads(1)
    env = factory(*args)
    while True:
        cmd, payload = conn.recv()
        if cmd == "close":
            return
        try:
            conn.send(getattr(env, cmd)(payload))
        except Exception as e:  # the main process re-raises it
            conn.send(e)


class EnvPool:
    """``count`` worker processes, each holding one environment made by ``factory(*args)``."""

    def __init__(self, count, factory=TaskEnv, *args):
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for _ in range(count):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_serve, args=(child, factory, args), daemon=True)
            proc.start()
            self.conns.append(parent)
            self.procs.append(proc)

    def __len__(self):
        return len(self.conns)

    def send(self, i, cmd, payload):
        self.conns[i].send((cmd, payload))

    def recv(self, i):
        out = self.conns[i].recv()
        if isinstance(out, Exception):
            raise out
        return out

    def close(self):
        for conn in self.conns:
            conn.send(("close", None))
        for proc in self.procs:
            proc.join()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def default_count():
    """One environment worker per CPU core this process may use (keeping one for itself), within the memory."""
    count = len(os.sched_getaffinity(0)) - 1
    return max(1, min(count, int(MEMORY_SHARE * memory_mb() / ENV_MB)))


@dataclass
class Job:
    """One episode from ``init`` with seed stream ``seed``: the policy alone, exploring with SOE for
    the whole episode (``explore`` "soe" or "sime", noise scale ``scale``, recorded as a correction, as
    rollout.run_episode does), or with a ``selector``. ``key`` comes back with the episode. To go on
    from step ``start_step`` of an episode, ``init`` holds its state there and ``history`` the observations
    recorded before it (Segment.obs); ``horizon`` stays the episode's."""

    key: object
    init: object
    seed: object
    horizon: int
    explore: str | None = None
    scale: float | None = None
    selector: object = None
    start_step: int = 0
    history: list = field(default_factory=list)

    def __post_init__(self):
        if self.explore not in (None, "soe", "sime"):
            raise ValueError(f"unknown exploration {self.explore!r}")
        if self.explore is not None and self.selector is not None:
            raise ValueError("an episode either explores or selects")


@dataclass
class _Live:
    job: Job
    seg: Segment
    obs: dict
    state: np.ndarray
    aux: dict
    started: float
    step: int = 0
    plan: list = field(default_factory=list)


def _policy_obs(obs):
    """The observation as the policy takes it: images back to float CHW in [0, 1] (exact)."""
    return {k: (v.transpose(2, 0, 1) / 255.0 if k.endswith("_image") else v) for k, v in obs.items()}


def run_episodes(pool, model, policy_cfg, device, jobs, candidates=1, execute=None):
    """Run ``jobs`` in the environments of ``pool``, one episode per environment at a time; yield
    (key, Episode, seconds) as each finishes. ``candidates``: the most chunks one episode asks for at
    a step (a selector's), which fixes the batch size.

    A prediction call costs about the same for one episode as for all (1.7 s for the study's `Transport`
    policy, against 0.1 s for a step of every environment), so episodes start only every ``execute`` steps: then all
    of them predict at the same steps, one call each time, and a freed environment waits at most
    ``execute`` - 1 steps."""
    slots = len(pool)
    policies = [ChunkPolicy(model, policy_cfg, device) for _ in range(slots)]
    for p in policies:
        p.execute = execute
    played = policies[0].execute or model.horizon - policies[0].first
    pending, live, idle, tick = iter(jobs), {}, [], 0

    def start(free):
        loading = {}
        for slot in free:
            job = next(pending, None)
            if job is not None:
                policies[slot].reset()
                policies[slot].remember([_policy_obs(o) for o in job.history])
                pool.send(slot, "load", job.init)
                loading[slot] = job
        for slot, job in loading.items():
            obs, state, aux = pool.recv(slot)
            live[slot] = _Live(
                job=job,
                seg=Segment(start_step=job.start_step),
                obs=obs,
                state=state,
                aux=aux,
                started=time.time(),
                step=job.start_step,
            )

    start(range(slots))
    while live:
        tick += 1
        requests, owners = [], []
        for slot, s in live.items():
            policy = policies[slot]
            if policy.queue_length():
                continue
            obs = _policy_obs(s.obs)
            if s.job.selector is not None:
                s.plan = s.job.selector.plan(s.step, s.job.seed)
                base, scale = _base(s.job.seed), s.job.selector.scale
                for j, kind in s.plan:
                    soe = kind == "soe"
                    requests.append(
                        (policy, obs, s.step, (*base, CANDIDATE + j), "soe" if soe else None, scale if soe else None)
                    )
                    owners.append(slot)
            else:
                requests.append((policy, obs, s.step, s.job.seed, s.job.explore, s.job.scale))
                owners.append(slot)
        predicted = {}
        if requests:
            for slot, result in zip(owners, predict_many(requests, slots, slots * candidates)):
                predicted.setdefault(slot, []).append(result)
        for slot, s in live.items():
            policy, seg, chosen = policies[slot], s.seg, None
            if slot in predicted:
                cands = predicted[slot]
                i = 0
                if s.job.selector is not None:
                    i, chosen = s.job.selector.choose(s.step, s.plan, cands)
                policy.queue_chunk(*cands[i])
            seg.states.append(s.state)
            seg.aux.append(s.aux)
            seg.obs.append(s.obs)
            action = policy.act(_policy_obs(s.obs), s.step, s.job.seed)
            new = slot in predicted
            seg.seeds.append(policy.last_seed if new else None)
            seg.eps.append(policy.last_eps if new else None)
            seg.cond.append(policy.last_cond if new else None)
            seg.targets.append(policy.last_targets if new else None)
            seg.chosen.append(chosen)
            seg.actions.append(np.asarray(action))
            seg.actors.append("correction" if s.job.explore is not None else "policy")
            pool.send(slot, "step", A.to_env_action(action))
        done = []
        for slot, s in live.items():
            s.obs, success, s.state, s.aux = pool.recv(slot)
            s.step += 1
            if success or s.step >= s.job.horizon:
                s.seg.success = bool(success)
                s.seg.states.append(s.state)
                s.seg.aux.append(s.aux)
                done.append(slot)
        for slot in done:
            s = live.pop(slot)
            yield (
                s.job.key,
                Episode(seed=s.job.seed, model_xml=s.job.init.model_xml, segment=s.seg),
                time.time() - s.started,
            )
        idle += done
        if not live:  # nothing to keep in step with: the beat starts again
            tick = 0
        if tick % played == 0:  # in step with the other episodes' predictions
            start(idle)
            idle = []
