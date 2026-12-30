"""The AUC within a scene of scripts/value_within_episode.py, on made-up values."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

path = Path(__file__).resolve().parents[1] / "scripts" / "value_within_episode.py"
spec = importlib.util.spec_from_file_location("value_within_episode", path)
W = importlib.util.module_from_spec(spec)
spec.loader.exec_module(W)


def test_equal_values_give_one_half_and_separated_values_one():
    rows = []
    for scene in range(5):
        for k in range(4):
            success = k < 2
            rows.append({"index": scene, "attempt": k, "success": success, "t": 0, "value": 0.7})
            rows.append({"index": scene, "attempt": k, "success": success, "t": 8, "value": 0.9 if success else 0.2})
    table = W.within_scene_auc(pd.DataFrame(rows), reps=200).set_index("t")
    assert table.loc[0, "auc"] == 0.5 and table.loc[8, "auc"] == 1.0
    assert table.loc[8, "scenes"] == 5


def test_scenes_with_one_outcome_and_scene_difficulty_do_not_count():
    # scene 0: only failures (left out); scenes 1, 2: easy scene high, hard scene low, but within each the
    # values do not follow the outcome, so the within-scene AUC stays at one half
    rows = [{"index": 0, "attempt": k, "success": False, "t": 0, "value": 0.1 * k} for k in range(3)]
    for scene, base in ((1, 0.9), (2, 0.1)):
        for k, success in enumerate((True, False, True, False)):
            rows.append(
                {"index": scene, "attempt": k, "success": success, "t": 0, "value": base + (0.01 if k < 2 else 0)}
            )
    table = W.within_scene_auc(pd.DataFrame(rows), reps=200)
    assert table.scenes.tolist() == [2] and np.isclose(table.auc.iloc[0], 0.5)
