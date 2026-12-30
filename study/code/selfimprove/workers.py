"""Worker processes that each hold one environment and one copy of the policy, sharing one GPU.

Simulation runs on the CPU and dominates the time, so one GPU serves many workers; each worker's
environment renders its camera images on that GPU (EGL) and runs the controller on absolute goals.
Every worker loads the policy with deterministic kernels; since each episode or branch reseeds the
policy from its own seed stream, a result does not depend on which worker ran it.

Two things learned the hard way. A worker holds about 4.5 GB (CUDA context, torch, simulator), so
memory limits the number of workers as well as CPU cores do: 12 workers on `Transport` ran out of 60 GB
after two hours. And a worker that dies must stop the run: ``multiprocessing.Pool`` silently replaces it
and waits forever for its lost job, whereas ``ProcessPoolExecutor`` raises ``BrokenProcessPool``.
"""

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

from selfimprove import task

WORKER_MB = 4500  # resident memory of one worker with camera images (Square, Transport)
MEMORY_SHARE = 0.75  # leave a quarter of the memory for the main process and peaks

_worker = {}


def _init(cfg, checkpoint):
    import torch

    from selfimprove import policy as P

    P.make_deterministic()
    torch.set_num_threads(1)
    _worker["env"] = task.make_env(cfg["task"]["dataset"], cfg["policy"]["obs"], absolute=True)
    _worker["policy"] = P.load_policy(checkpoint, device=torch.device(cfg["device"]))


def env():
    return _worker["env"]


def policy():
    return _worker["policy"]


def memory_mb():
    """The memory a run may fill: the environment variable SELFIMPROVE_MEMORY_MB where a run gets only a
    part of the machine, else the machine's."""
    given = os.environ.get("SELFIMPROVE_MEMORY_MB")
    return int(given) if given else os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 2**20


def default_count():
    """One worker per CPU core this process may use (keeping one for the main process), within the memory."""
    count = len(os.sched_getaffinity(0)) - 1
    return max(1, min(count, int(MEMORY_SHARE * memory_mb() / WORKER_MB)))


def run(cfg, checkpoint, count, fn, jobs):
    """Run ``fn(job)`` for every job in ``count`` workers with the policy at ``checkpoint``; yield
    the results as they finish."""
    with ProcessPoolExecutor(
        count, mp_context=mp.get_context("spawn"), initializer=_init, initargs=(cfg, str(checkpoint))
    ) as pool:
        for future in as_completed([pool.submit(fn, job) for job in jobs]):
            yield future.result()
