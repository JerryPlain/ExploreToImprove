"""The point of no return: where a failure stops being recoverable, and whether a perturbation still
rescues it.

This module holds the parts that do not touch the simulator, so that they can be tested on their own;
scripts/point_of_no_return.py runs the attempts. The code calls the point of no return the *frontier*.

Recoverability. From a step ``t`` of a failed episode, the simulator is restored and the policy
continues without exploration but with fresh noise (``reseed``), K times. Whether its success rate
there is below the threshold tau is decided with a 95 % Wilson interval; K grows (8, 16, 32) only
while the interval still contains tau. With no success, 16 trials are the fewest that can show a
rate below 0.2.

Frontier. The earliest measured step from which every later measured step is decided "below".
Recoverability need not fall monotonically along a failure, so the first "below" is not enough. A
failure whose last step is not "below" has no frontier.

Perturbation points around a frontier f, with the measuring step Delta of the task: f - 2 Delta and
f - Delta ("avoid": the policy alone still succeeds there sometimes), f and f + Delta ("recover":
it basically does not), and t = 0 ("restart", as SOE retries). A failure without a frontier gets t = 0
and the middle measured step ("no_frontier").

Seed streams. Every attempt has its own stream ``(*episode seed, t, k, arm code)``: it reproduces
the attempt exactly and never reuses the failed episode's noise.
"""

import numpy as np
import pandas as pd

from selfimprove.stats import wilson

# What is done from a point of a failure, with the last element of its attempts' seed streams.
ARMS = {
    "reseed": 0,  # the policy alone, with fresh noise
    "soe_one": 1,  # SOE's exploration for one chunk, then the policy alone
    "soe_all": 2,  # SOE's exploration in every chunk to the end
    "reseed_fresh": 3,  # reseed again, for a rate that did not decide where the frontier is (recheck_points.py)
    "replay": 4,  # the stored actions of a rescue's perturbed chunk (repeat_rescues.py)
    "same_eps": 5,  # its latent noise, with new diffusion noise (repeat_rescues.py)
    "soe_one_fresh": 6,  # soe_one again, with new latent noise (repeat_rescues.py)
    "borrowed": 7,  # the latent noise of the most alike other failure's rescue (borrow_rescues.py)
    "borrowed_cond": 8,  # the same, alike by the policy's observation features (borrow_rescues.py)
    "dispersion": 9,  # chunks sampled but never executed (moment_data.py)
}
BELOW, ABOVE, UNDECIDED = "below", "above", "undecided"


def stream(episode_seed, t, k, arm):
    """Seed stream of attempt ``k`` of ``arm`` from step ``t`` of the episode with ``episode_seed``."""
    seed = tuple(episode_seed) if isinstance(episode_seed, (tuple, list)) else (int(episode_seed),)
    return (*seed, int(t), int(k), ARMS[arm])


def grid(horizon, spacing):
    """Measuring steps 0, spacing, 2 spacing, ... before the episode limit."""
    return list(range(0, horizon, spacing))


def decide(successes, trials, tau):
    """Whether a success rate is below or above ``tau`` by its 95 % Wilson interval, or undecided."""
    lo, hi = wilson(successes, trials)
    if hi < tau:
        return BELOW
    if lo > tau:
        return ABOVE
    return UNDECIDED


def find_frontier(decisions):
    """Earliest step from which every measured step is "below"; None if the last one is not.

    ``decisions`` maps measured steps to decide()'s result.
    """
    frontier = None
    for t in sorted(decisions, reverse=True):
        if decisions[t] != BELOW:
            break
        frontier = t
    return frontier


def refine_steps(frontier, spacing, chunk):
    """Chunk boundaries strictly between the measured step before the frontier and the frontier."""
    if frontier is None or frontier == 0:
        return []
    return list(range(frontier - spacing + chunk, frontier, chunk))


def perturb_steps(frontier, measured, spacing, horizon):
    """Steps to perturb from, with their position relative to the frontier (see the module doc)."""
    out = {0: "restart"}
    if frontier is None:
        steps = sorted(measured)
        middle = steps[len(steps) // 2]
        if middle > 0:
            out[middle] = "no_frontier"
        return out
    for t, position in (
        (frontier - 2 * spacing, "avoid"),
        (frontier - spacing, "avoid"),
        (frontier, "recover"),
        (frontier + spacing, "recover"),
    ):
        if 0 < t < horizon:
            out[t] = position
    return out


def nonmonotone(decisions):
    """True if some step is decided "below" and a later one "above" (a recovery island)."""
    seen_below = False
    for t in sorted(decisions):
        if decisions[t] == BELOW:
            seen_below = True
        elif decisions[t] == ABOVE and seen_below:
            return True
    return False


def compare_observations(recorded, restored):
    """How a restored observation differs from the recorded one (both as task.storable makes them).

    Low-dimensional values must be identical; images are only measured. Transport's shoulder-camera
    images can differ by one intensity level for the same simulator state, depending on what the
    renderer drew before, so images are reported, not required equal. Episodes saved without images
    (scripts/rollout.py) give None: not measured.
    """
    lowdim = all(np.array_equal(recorded[k], restored[k]) for k in recorded if not k.endswith("_image"))
    diffs = [np.abs(recorded[k].astype(int) - restored[k].astype(int)) for k in recorded if k.endswith("_image")]
    if not diffs:
        return {"lowdim_exact": bool(lowdim), "image_max_diff": None, "image_pixels_differing": None}
    return {
        "lowdim_exact": bool(lowdim),
        "image_max_diff": int(max(d.max() for d in diffs)),
        "image_pixels_differing": int(sum(int((d.max(axis=-1) > 0).sum()) for d in diffs)),
    }


def gate(successes, n, threshold):
    """Three-way decision on a proportion against ``threshold`` by its 95 % Wilson interval."""
    lo, hi = wilson(successes, n)
    if lo > threshold:
        return "pass"
    if hi < threshold:
        return "fail"
    return "more data"


def bootstrap_mean(values, reps=10000, seed=0):
    """Mean of ``values`` and its 95 % percentile interval, resampling the values."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(len(values), size=(reps, len(values)))].mean(axis=1)
    return float(values.mean()), tuple(float(x) for x in np.percentile(means, [2.5, 97.5]))


# -- analysis of a finished run (tables written by scripts/point_of_no_return.py) -------------------


def _rate_by_point(attempts, arm):
    """Success rate of ``arm`` at every (split, index, t) where it ran."""
    part = attempts[attempts.arm == arm]
    return part.groupby(["split", "index", "t"]).success.mean()


def summarize(attempts, points, failures, threshold, perturb_arms=("soe_one", "soe_all")):
    """The answers to the study's first question, and what describes them.

    ``rescued_share``: does a perturbation after step 0 save more than ``threshold`` of the failures?
    ``gain_soe_one``, ``gain_soe_all``: is perturbing better than fresh noise at the same moments?

    ``attempts``: one row per attempt (split, index, t, arm, k, success, cost).
    ``points``: one row per (failure, t) that was perturbed, with its ``position`` (restart, avoid,
    recover, no_frontier) and ``touched`` (a robot had touched an object by then).
    ``failures``: one row per failure with ``frontier`` (NaN if none), ``nonmonotone``, ``time_limited``.
    """
    reseed = _rate_by_point(attempts, "reseed")
    later = points[points.t > 0]
    out = {
        "failures": int(len(failures)),
        "with_frontier": int(failures.frontier.notna().sum()),
        "nonmonotone": int(failures.nonmonotone.sum()),
        "time_limited_frontiers": int(failures.time_limited.sum()),
    }
    rel = (failures.frontier / failures.horizon).dropna()
    out["frontier_relative_position_quartiles"] = (
        [round(float(x), 3) for x in rel.quantile([0.25, 0.5, 0.75])] if len(rel) else None
    )

    # a failure counts as rescued if any perturbation succeeded from some t > 0
    key = ["split", "index", "t"]
    perturbed = attempts[attempts.arm.isin(perturb_arms)].merge(later[key], on=key)
    rescued = perturbed.groupby(["split", "index"]).success.any()
    rescued = rescued.reindex(pd.MultiIndex.from_frame(failures[["split", "index"]]), fill_value=False)
    k, n = int(rescued.sum()), len(rescued)
    out["rescued_share"] = {
        "rescued": k,
        "failures": n,
        "share": k / n if n else None,
        "ci95": wilson(k, n),
        "threshold": threshold,
        "decision": gate(k, n, threshold),
    }

    # per failure, mean over its t > 0 points of (perturbation rate - reseed rate)
    for arm in perturb_arms:
        rate = _rate_by_point(attempts, arm)
        diff = (rate - reseed).dropna()
        diff = diff[diff.index.isin(pd.MultiIndex.from_frame(later[key]))]
        per_failure = diff.groupby(level=["split", "index"]).mean()
        if len(per_failure):
            mean, ci = bootstrap_mean(per_failure.to_numpy())
            out[f"gain_{arm}"] = {
                "failures": int(len(per_failure)),
                "mean_difference": mean,
                "ci95": ci,
                "decision": "holds" if ci[0] > 0 else "does not hold",
            }

    # success by position and arm, with environment steps
    merged = attempts.merge(points[key + ["position", "touched"]], on=key)
    by = {}
    for (position, arm), part in merged.groupby(["position", "arm"]):
        s, m, steps = int(part.success.sum()), len(part), int(part.cost.sum())
        by[f"{position}/{arm}"] = {
            "attempts": m,
            "successes": s,
            "rate": s / m,
            "ci95": wilson(s, m),
            "env_steps": steps,
            "successes_per_1k_steps": 1000 * s / max(steps, 1),
        }
    out["by_position"] = by

    # how far a perturbation moves the latest rescuable step past the policy's own frontier
    ok = perturbed[perturbed.success].groupby(["split", "index"]).t.max().rename("latest")
    shift = failures.set_index(["split", "index"]).join(ok, how="inner").dropna(subset=["frontier"])
    shift = shift.latest - shift.frontier
    out["latest_rescue_minus_frontier_quartiles"] = (
        [float(x) for x in shift.quantile([0.25, 0.5, 0.75])] if len(shift) else None
    )

    # rescues from points where no object had been touched yet (reachable on a real robot by
    # putting the objects back and moving the arm to the recorded pose)
    hits = merged[merged.arm.isin(perturb_arms) & merged.success & (merged.t > 0)].drop_duplicates(key)
    out["rescue_points_untouched"] = {"points": int(len(hits)), "untouched": int((~hits.touched).sum())}

    out["env_steps"] = {arm: int(part.cost.sum()) for arm, part in attempts.groupby("arm")}
    return out


def image_noise(restore_check):
    """How much the images of restored states differed from the recorded ones (tables/restore_check.csv)."""
    rc = restore_check
    if rc.image_max_diff.isna().all():
        return {"steps": int(len(rc)), "measured": False}
    return {
        "steps": int(len(rc)),
        "steps_with_differing_images": int((rc.image_max_diff > 0).sum()),
        "max_diff": int(rc.image_max_diff.max()),
        "max_pixels_differing": int(rc.image_pixels_differing.max()),
    }
