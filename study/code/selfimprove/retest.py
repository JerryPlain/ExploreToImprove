"""Skill or luck: does a rescue work again when it is repeated?

The parts that do not touch the simulator: which rescues are repeated, and how the repetitions are
compared. A "stored chunk" is the perturbed chunk of a rescue, i.e. of a successful "soe_one" attempt
of scripts/point_of_no_return.py at a point with t > 0; at each such point the first ``per_point`` of
them by attempt number are used (fixed in advance, never picked by outcome).

Arms (the first chunk; the policy then takes over with a new seed stream every time):
    replay     the stored chunk's actions, executed as recorded
    same_eps   the stored chunk's latent noise, the chunk generated again (new diffusion noise)
    fresh      a newly drawn perturbation, for comparison
"""

import pandas as pd

from selfimprove.frontier import bootstrap_mean

STORED_ARMS = ("replay", "same_eps")
CONTROL = "fresh"
SMALL = 0.05  # a difference that holds but is smaller than this is reported as small


def stored_chunks(attempts, points, per_point):
    """The stored chunks to retest: per point with t > 0, the first ``per_point`` successful
    "soe_one" attempts by attempt number k, with the point's position relative to the frontier."""
    key = ["split", "index", "t"]
    hits = attempts[(attempts.arm == "soe_one") & (attempts.t > 0) & attempts.success]
    hits = hits.sort_values(key + ["k"]).groupby(key).head(per_point)
    return hits[key + ["k"]].merge(points[key + ["position"]], on=key).reset_index(drop=True)


def point_rates(attempts, arm):
    """Success rate of ``arm`` at every point; the stored chunks of a point are pooled."""
    return attempts[attempts.arm == arm].groupby(["split", "index", "t"]).success.mean()


def decision(attempts, arm, positions=None):
    """Mean over failures of the mean over their points of (rate of ``arm`` - rate of ``fresh``),
    with a 95 % bootstrap interval over failures; holds if the interval lies above 0."""
    diff = (point_rates(attempts, arm) - point_rates(attempts, CONTROL)).dropna()
    if positions is not None:
        pos = attempts.drop_duplicates(["split", "index", "t"]).set_index(["split", "index", "t"]).position
        diff = diff[pos.reindex(diff.index).isin(positions).to_numpy()]
    per_failure = diff.groupby(level=["split", "index"]).mean()
    if not len(per_failure):
        return None
    mean, ci = bootstrap_mean(per_failure.to_numpy())
    holds = ci[0] > 0
    return {
        "failures": int(len(per_failure)),
        "points": int(len(diff)),
        "mean_difference": mean,
        "ci95": ci,
        "decision": "holds" if holds else "does not hold",
        "small": bool(holds and mean < SMALL),
    }


def reliability(attempts, arm="replay"):
    """How often each stored chunk succeeds again: counts of (successes, tries) over stored chunks."""
    per = attempts[attempts.arm == arm].groupby(["split", "index", "t", "stored_k"]).success.agg(["sum", "count"])
    return {f"{int(s)}/{int(n)}": int(c) for (s, n), c in per.value_counts().sort_index().items()}


def pair_agreement(attempts, arm="replay"):
    """At points with two stored chunks: how often both, one, or neither beat the point's fresh rate."""
    rate = attempts[attempts.arm == arm].groupby(["split", "index", "t", "stored_k"]).success.mean()
    fresh = point_rates(attempts, CONTROL)
    out = {"both": 0, "one": 0, "neither": 0}
    for key, part in rate.groupby(level=["split", "index", "t"]):
        if len(part) == 2 and key in fresh.index:
            above = int((part.to_numpy() > fresh[key]).sum())
            out[("neither", "one", "both")[above]] += 1
    return out


def steps_per_success(attempts):
    """Successes per 1000 environment steps, by arm."""
    g = attempts.groupby("arm")
    return {arm: 1000 * float(part.success.sum()) / max(int(part.cost.sum()), 1) for arm, part in g}


def summarize(attempts):
    """The answers of the study's second question from a table of attempts, and what describes them."""
    out = {"attempts": int(len(attempts)), "by_arm": {}}
    for arm, part in attempts.groupby("arm"):
        out["by_arm"][arm] = {
            "attempts": int(len(part)),
            "rate": float(part.success.mean()),
            "env_steps": int(part.cost.sum()),
        }
    out["decisions"] = {arm: decision(attempts, arm) for arm in STORED_ARMS}
    out["by_position"] = {
        pos: {arm: decision(attempts, arm, [pos]) for arm in STORED_ARMS} for pos in ("avoid", "recover")
    }
    out["reliability_replay"] = reliability(attempts, "replay")
    out["reliability_same_eps"] = reliability(attempts, "same_eps")
    out["pair_agreement_replay"] = pair_agreement(attempts, "replay")
    out["successes_per_1k_steps"] = steps_per_success(attempts)
    return out


def table_of(rows):
    """Attempts as a table, sorted."""
    return (
        pd.DataFrame(rows)
        .sort_values(["index", "t", "arm", "stored_k", "r"], na_position="first")
        .reset_index(drop=True)
    )
