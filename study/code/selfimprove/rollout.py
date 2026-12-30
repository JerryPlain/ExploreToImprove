"""Running episodes and branches, recording everything needed later.

Both an ordinary episode and a branch are a *segment*: start from a simulator state at some
episode step, act until success or the episode horizon, and record every state, observation,
action, and who chose it. The only difference is that a branch begins with a correction (H steps
chosen by something other than the policy's normal path) and then hands control back.

Who acts at each step:
    correction   the first ``correction.steps`` steps of a branch
    policy       every other step; after a correction the planned queue is cleared first (hand-back)

Actions are absolute (actions.py) and recorded as such; the environment, with its controller on
absolute goals, gets them with the rotation as axis-angle. Images are recorded as the datasets store
them (uint8, height x width x 3), so recorded episodes are training data as they are. The cost of a
segment is the number of environment steps it executed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from selfimprove import actions as A
from selfimprove import task


@dataclass
class Correction:
    """How the first steps of a branch are chosen.

    kind "soe"        SOE's exploration path (explore.py) with noise scale ``scale`` and seed stream ``stream``;
                      with ``eps``, every chunk it predicts uses that latent noise instead of a new draw
    kind "sime"       SIME's condition noise of scale ``scale``, seed stream ``stream``
    kind "resample"   normal path with a different seed stream (the control)
    kind "actions"    a fixed sequence of environment actions (used by tests)
    kind "replay"     a fixed sequence of absolute actions as the policy gives them, e.g. a recorded
                      chunk of an earlier branch; recorded like the policy's own actions
    """

    kind: str
    steps: int
    stream: object = None
    scale: float | None = None
    actions: np.ndarray | None = None
    eps: np.ndarray | None = None

    def __post_init__(self):
        if self.kind not in ("soe", "sime", "resample", "actions", "replay"):
            raise ValueError(f"unknown correction kind {self.kind!r}")
        if self.kind in ("soe", "sime") and self.scale is None:
            raise ValueError(f"an {self.kind} correction needs a noise scale")
        if self.kind in ("actions", "replay") and (self.actions is None or len(self.actions) < self.steps):
            raise ValueError(f"an {self.kind} correction needs at least `steps` actions")
        if self.eps is not None and self.kind != "soe":
            raise ValueError("a given eps needs an soe correction")


@dataclass
class Segment:
    start_step: int
    states: list = field(default_factory=list)  # MuJoCo state before each executed step, then the final state
    aux: list = field(default_factory=list)  # matching hidden simulator state (task.get_aux)
    obs: list = field(default_factory=list)  # observation used to choose each action (images as uint8 HWC)
    actions: list = field(default_factory=list)
    actors: list = field(default_factory=list)  # "correction" or "policy"
    seeds: list = field(default_factory=list)  # seed of a newly predicted chunk at this step, else None
    eps: list = field(default_factory=list)  # SOE latent noise of a newly predicted exploring chunk, else None
    cond: list = field(default_factory=list)  # observation encoder's output where a chunk is predicted, else None
    targets: list = field(default_factory=list)  # that chunk as the model gives it (normalized targets), else None
    chosen: list = field(default_factory=list)  # where a selector chose the chunk: its candidate kind, else None
    queue_at_handback: int | None = None  # planned actions discarded at hand-back
    success: bool = False

    @property
    def cost(self):
        return len(self.actions)

    @property
    def end_step(self):
        return self.start_step + len(self.actions)

    def snapshot(self, step):
        """Snapshot of the state at episode step ``step`` (before its action)."""
        i = step - self.start_step
        if not 0 <= i < len(self.states):
            raise IndexError(f"step {step} is outside this segment")
        return task.Snapshot(step=step, state=self.states[i], aux=self.aux[i])


def run_segment(env, policy, obs, start_step, horizon, stream, correction=None, selector=None):
    """Act from the current simulator state until success or ``horizon`` and record everything.

    ``obs`` is the observation of the current state; ``stream`` is the policy's seed stream for
    every step it controls. The simulator must already be at the state belonging to ``start_step``.
    With a ``selector`` (verifier.Selector), every chunk the policy would predict is instead chosen
    by it among several plans.
    """
    seg = Segment(start_step=start_step)
    policy.reset()
    corr_end = start_step + (correction.steps if correction is not None else 0)
    for step in range(start_step, horizon):
        seg.states.append(task.get_state(env))
        seg.aux.append(task.get_aux(env))
        seg.obs.append(task.storable(obs))
        if correction is not None and step == corr_end:
            # hand-back: whatever was planned during the correction is discarded
            seg.queue_at_handback = policy.queue_length()
            policy.clear_queue()
        actor = "correction" if step < corr_end else "policy"
        if actor == "correction" and correction.kind in ("actions", "replay"):
            action = np.asarray(correction.actions[step - start_step])
            seed = eps = cond = targets = chosen = None
            env_action = action if correction.kind == "actions" else A.to_env_action(action)
        else:
            explore = scale = given_eps = None
            use_stream = stream
            if actor == "correction":
                use_stream = correction.stream
                if correction.kind in ("soe", "sime"):
                    explore, scale, given_eps = correction.kind, correction.scale, correction.eps
            predicts = policy.queue_length() == 0
            chosen = None
            if predicts and selector is not None and actor == "policy":
                chosen = selector(policy, obs, step, use_stream)
            action = policy.act(obs, step, use_stream, explore, scale, given_eps)
            seed = policy.last_seed if predicts else None
            eps = policy.last_eps if predicts else None
            cond = policy.last_cond if predicts else None
            targets = policy.last_targets if predicts else None
            env_action = A.to_env_action(action)
        seg.seeds.append(seed)
        seg.eps.append(eps)
        seg.cond.append(cond)
        seg.targets.append(targets)
        seg.chosen.append(chosen)
        seg.actions.append(np.asarray(action))
        seg.actors.append(actor)
        env.step(env_action)
        obs = task.observe(env)
        if task.is_success(env):
            seg.success = True
            break
    seg.states.append(task.get_state(env))
    seg.aux.append(task.get_aux(env))
    return seg


@dataclass
class InitialState:
    """A starting configuration of the task: scene, simulator state, and the matching hidden state."""

    model_xml: str
    state: np.ndarray
    aux: dict


@dataclass
class Episode:
    """An ordinary episode: the policy alone, from an initial state, with one seed stream."""

    seed: int
    model_xml: str
    segment: Segment

    @property
    def success(self):
        return self.segment.success


def run_episode(env, policy, init, seed, horizon, explore=None, scale=None, selector=None):
    """Run the policy from an ``InitialState`` with seed stream ``seed``.

    ``explore`` "soe" or "sime" explores for the whole episode with noise scale ``scale``, as SOE's
    retries of failed episodes do; a ``selector`` chooses every chunk among several plans instead.
    """
    if explore is not None and selector is not None:
        raise ValueError("an episode either explores or selects")
    obs = task.load_scene(env, init.model_xml, init.state, init.aux)
    corr = None
    if explore is not None:
        corr = Correction(kind=explore, steps=horizon, stream=seed, scale=scale)
    seg = run_segment(env, policy, obs, start_step=0, horizon=horizon, stream=seed, correction=corr, selector=selector)
    return Episode(seed=seed, model_xml=init.model_xml, segment=seg)


def sample_initial_state(env):
    """Draw a new initial state from the task distribution (uses numpy's global random state)."""
    env.reset()
    return InitialState(model_xml=task.get_model(env), state=task.get_state(env), aux=task.get_aux(env))
