"""The point of no return and its numbers (selfimprove/frontier.py).

The Wilson decision must need 16 failures in a row to call a rate below 0.2; the frontier must be
the start of the final run of "below" steps, not the first "below"; refinement and perturbation
steps must sit where they should; and the answers must come out as worked out by hand.
"""

import numpy as np
import pandas as pd
import pytest
from selfimprove import frontier as F

B, A, U = F.BELOW, F.ABOVE, F.UNDECIDED


def test_streams_differ_by_arm_step_and_attempt():
    s = F.stream((1, 7), 40, 3, "soe_one")
    assert s == (1, 7, 40, 3, 1)
    assert len({F.stream((1, 7), t, k, arm) for t in (0, 20) for k in (0, 1) for arm in F.ARMS}) == 4 * len(F.ARMS)
    assert F.stream((1, 7), 40, 3, "reseed_fresh") != F.stream((1, 7), 40, 3, "reseed")


def test_grid():
    assert F.grid(400, 40) == list(range(0, 400, 40))
    assert F.grid(700, 60)[-1] == 660


def test_decide_needs_enough_trials():
    assert F.decide(0, 8, 0.2) == U  # upper bound 0.32
    assert F.decide(0, 16, 0.2) == B  # upper bound 0.19
    assert F.decide(1, 16, 0.2) == U
    assert F.decide(8, 8, 0.2) == A
    assert F.decide(4, 8, 0.2) == A  # lower bound 0.22
    assert F.decide(0, 0, 0.2) == U


def test_frontier_is_the_start_of_the_final_below_run():
    assert F.find_frontier({0: A, 40: A, 80: B, 120: B}) == 80
    # a recovery island: "below" at 80, recoverable again at 120
    d = {0: A, 40: U, 80: B, 120: A, 160: B, 200: B}
    assert F.find_frontier(d) == 160
    assert F.nonmonotone(d)
    assert not F.nonmonotone({0: A, 40: B, 80: B})
    assert F.find_frontier({0: A, 40: B, 80: U}) is None  # the last step is not decided below
    assert F.find_frontier({0: B, 40: B}) == 0


def test_refine_steps():
    assert F.refine_steps(120, 40, 20) == [100]
    assert F.refine_steps(300, 60, 20) == [260, 280]
    assert F.refine_steps(0, 40, 20) == []
    assert F.refine_steps(None, 40, 20) == []


def test_perturb_steps():
    assert F.perturb_steps(120, range(0, 400, 40), 40, 400) == {
        0: "restart",
        40: "avoid",
        80: "avoid",
        120: "recover",
        160: "recover",
    }
    assert F.perturb_steps(40, range(0, 400, 40), 40, 400) == {0: "restart", 40: "recover", 80: "recover"}
    assert F.perturb_steps(0, range(0, 400, 40), 40, 400) == {0: "restart", 40: "recover"}
    assert F.perturb_steps(360, range(0, 400, 40), 40, 400) == {
        0: "restart",
        280: "avoid",
        320: "avoid",
        360: "recover",
    }
    assert F.perturb_steps(None, range(0, 400, 40), 40, 400) == {0: "restart", 200: "no_frontier"}
    assert F.perturb_steps(None, [0], 40, 400) == {0: "restart"}


def test_compare_observations():
    rec = {"robot0_eef_pos": np.array([0.1, 0.2, 0.3]), "cam_image": np.zeros((4, 4, 3), dtype=np.uint8)}
    same = {k: v.copy() for k, v in rec.items()}
    assert F.compare_observations(rec, same) == {"lowdim_exact": True, "image_max_diff": 0, "image_pixels_differing": 0}
    noisy = {k: v.copy() for k, v in rec.items()}
    noisy["cam_image"][1, 2, 0] = 1
    noisy["cam_image"][3, 3, :] = 2
    assert F.compare_observations(rec, noisy) == {
        "lowdim_exact": True,
        "image_max_diff": 2,
        "image_pixels_differing": 2,
    }
    from selfimprove.task import without_images

    assert F.compare_observations(without_images(rec), same) == {
        "lowdim_exact": True,
        "image_max_diff": None,
        "image_pixels_differing": None,
    }
    moved = {k: v.copy() for k, v in rec.items()}
    moved["robot0_eef_pos"][0] += 1e-12
    assert not F.compare_observations(rec, moved)["lowdim_exact"]


def test_gate():
    assert F.gate(30, 60, 0.10) == "pass"
    assert F.gate(0, 60, 0.10) == "fail"
    assert F.gate(6, 60, 0.10) == "more data"


def _toy_run():
    """Two failures. Failure 1: rescued from t = 40 by soe_one; failure 2: never rescued."""
    rows = []

    def add(index, t, arm, successes, n):
        for k in range(n):
            rows.append(
                {"split": "pool", "index": index, "t": t, "arm": arm, "k": k, "success": k < successes, "cost": 100}
            )

    for index in (1, 2):
        for t in (0, 40, 80):
            add(index, t, "reseed", 1 if t == 40 and index == 1 else 0, 8)
        add(index, 0, "soe_all", 0, 8)
        add(index, 0, "soe_one", 0, 8)
    add(1, 40, "soe_one", 4, 8)  # 0.5 against reseed 1/8
    add(1, 40, "soe_all", 0, 8)
    add(1, 80, "soe_one", 0, 8)
    add(1, 80, "soe_all", 0, 8)
    add(2, 40, "soe_one", 0, 8)
    add(2, 40, "soe_all", 0, 8)
    attempts = pd.DataFrame(rows)
    points = pd.DataFrame(
        [
            {"split": "pool", "index": i, "t": t, "position": p, "touched": t >= 80}
            for i in (1, 2)
            for t, p in ((0, "restart"), (40, "avoid"), (80, "recover"))
            if not (i == 2 and t == 80)
        ]
    )
    failures = pd.DataFrame(
        [
            {
                "split": "pool",
                "index": 1,
                "frontier": 80.0,
                "horizon": 400,
                "nonmonotone": False,
                "time_limited": False,
            },
            {
                "split": "pool",
                "index": 2,
                "frontier": np.nan,
                "horizon": 400,
                "nonmonotone": False,
                "time_limited": False,
            },
        ]
    )
    return attempts, points, failures


def test_summarize_toy_run():
    m = F.summarize(*_toy_run(), threshold=0.10)
    assert m["rescued_share"]["rescued"] == 1 and m["rescued_share"]["failures"] == 2
    # failure 1: points 40 (0.5 - 0.125) and 80 (0 - 0) -> 0.1875; failure 2: point 40 (0 - 0) -> 0
    assert m["gain_soe_one"]["mean_difference"] == pytest.approx((0.1875 + 0.0) / 2)
    assert m["gain_soe_all"]["mean_difference"] == pytest.approx(-0.0625 / 2)
    assert m["by_position"]["avoid/soe_one"]["successes"] == 4
    assert m["latest_rescue_minus_frontier_quartiles"][1] == -40
    assert m["rescue_points_untouched"] == {"points": 1, "untouched": 1}
    assert m["with_frontier"] == 1
