"""Fixed sets of initial states (debugging, practice, evaluation, the verifier's training data).

Initial states come from the simulator, not from the demonstrations: every reset places the objects
at random. Each initial state is drawn from its own seed, derived from ``(split_id, index)``, so a
split can be extended later without changing the states it already has, and different splits never
share a state. Split ids and sizes are set in the config (``splits``).
"""

import pickle

import numpy as np

from selfimprove import rollout


def initial_state_seed(split_id, index):
    """Seed of numpy's global generator for drawing initial state ``index`` of split ``split_id``.

    The spawn key keeps this stream apart from the policy's seed stream, which is derived from the
    same ``(split_id, index)``.
    """
    seq = np.random.SeedSequence([split_id, index], spawn_key=(1,))
    return int(seq.generate_state(1, dtype=np.uint32)[0])


def draw(env, split_id, index):
    """Initial state ``index`` of split ``split_id``; the same arguments always give the same state."""
    np.random.seed(initial_state_seed(split_id, index))
    return rollout.sample_initial_state(env)


def save(path, states):
    """Save a split as {index: InitialState}."""
    with open(path, "wb") as f:
        pickle.dump(states, f)


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)
