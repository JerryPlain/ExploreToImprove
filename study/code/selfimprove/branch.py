"""Going back: restore a moment of an episode, act differently for a while, hand back, run to the end.

A branch is fully described by the episode it comes from, the step it starts at, the correction,
and the seed stream the policy uses after hand-back. It runs in the real simulator; its success is
the environment's own success check, and its cost is the number of steps it executed.
"""

from dataclasses import dataclass

from selfimprove import task
from selfimprove.rollout import Correction, Segment, run_segment


@dataclass
class Branch:
    episode_seed: int
    start_step: int
    correction: Correction
    stream: object
    segment: Segment

    @property
    def success(self):
        return self.segment.success

    @property
    def cost(self):
        return self.segment.cost


def run_branch(env, policy, model_xml, snapshot, horizon, stream, correction=None, episode_seed=None):
    """Run one branch from ``snapshot`` within the remaining horizon.

    ``stream`` is the policy's seed stream after hand-back. Using the original episode's stream with
    no correction must reproduce the original episode from ``snapshot.step`` on (tests/test_branch.py),
    if a chunk of actions began at that step. The policy starts here without earlier observations: a
    policy that sees two steps is replayed with vec_rollout.Job and its ``history`` instead.
    """
    if not 0 <= snapshot.step < horizon:
        raise ValueError(f"branch step {snapshot.step} outside the horizon {horizon}")
    obs = task.load_scene(env, model_xml, snapshot.state, snapshot.aux)
    seg = run_segment(env, policy, obs, start_step=snapshot.step, horizon=horizon, stream=stream, correction=correction)
    return Branch(
        episode_seed=episode_seed, start_step=snapshot.step, correction=correction, stream=stream, segment=seg
    )
