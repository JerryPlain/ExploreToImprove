"""Try again: from the start of an episode or from any moment in it."""

from __future__ import annotations

import numpy as np


def go_on(world, policy, states: np.ndarray, moments, noise, first: np.ndarray | None = None):
    """Let the policy act from every state to the end of its episode.

    ``moments`` says in which chunk of the episode each state is: 0 is the start, and a later one has less time left.
    ``noise`` is a random generator, or the random numbers themselves, (n, chunks, size): the same numbers give the same
    attempt. ``first`` (n, chunk, numbers of an action) replaces the first plan.

    Returns the paths (n, steps + 1, columns) and who succeeded. A path stands still before its moment and after the
    chunk in which it succeeds.
    """
    moments, chunks = np.broadcast_to(moments, len(states)), world.steps // world.chunk
    if isinstance(noise, np.random.Generator):
        noise = noise.standard_normal((len(states), chunks, policy.size))
    paths = np.repeat(states[:, None], world.steps + 1, axis=1)
    done = world.solved(states)
    for now in range(moments.min(initial=chunks), chunks):
        acting = np.flatnonzero((moments <= now) & ~done)
        if not len(acting):
            break
        at = now * world.chunk
        plans = policy.plan(world.observe(paths[acting, at]), noise[acting, now])
        if first is not None:
            begins = moments[acting] == now
            plans[begins] = first[acting[begins]]
        after = world.run(paths[acting, at], plans)
        paths[acting, at + 1 : at + world.chunk + 1] = after
        paths[acting, at + world.chunk + 1 :] = after[:, -1:]
        done[acting] = world.solved(after).any(axis=1)
    return paths, done
