"""The configs in configs/: complete, and consistent in themselves."""

import numpy as np
import pytest
from selfimprove.config import ROOT, load_config
from selfimprove.policy import build_model

NAMES = sorted(p.stem for p in (ROOT / "configs").glob("*.yaml"))


@pytest.mark.parametrize("name", NAMES)
def test_config_is_consistent(name):
    cfg = load_config(name)
    task, policy = cfg["task"], cfg["policy"]
    assert name.startswith(task["name"]) and policy["action_dim"] == 10 * task["arms"]
    images = [k for k, m in policy["obs"].items() if m["type"] == "rgb"]
    assert bool(images) == ("image" in name)
    lo, hi = (np.reshape(policy[k], (task["arms"], 3)) for k in ("position_min", "position_max"))
    assert (lo < hi).all()
    ids = [split_id for split_id, _ in cfg["splits"].values()]
    assert len(set(ids)) == len(ids), "two splits with one id would share their scenes"
    assert ("iterations" in cfg["train"]) != ("epochs" in cfg["train"])
    if "frontier" in cfg:
        assert cfg["frontier"]["spacing"] % policy["chunk"] == 0, "failures are measured where chunks begin"


@pytest.mark.parametrize("name, numbers", [("square_lowdim", 23), ("transport_lowdim", 59)])
def test_low_dim_policies_see_what_diffusion_policys_see(name, numbers):
    """Per step the object, and position, rotation and gripper of every arm: Square 14 + 9, Transport 41 + 2 x 9."""
    model = build_model(load_config(name)["policy"])
    assert model.encoder.output_dim == numbers and len(model.encoder.nets) == 0
