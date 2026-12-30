"""Loading the YAML configs in configs/."""

from pathlib import Path

import yaml

# the folder that holds selfimprove/, scripts/, configs/, datasets/ and runs/
ROOT = Path(__file__).resolve().parents[1]


def load_config(name_or_path):
    """A config by name (configs/<name>.yaml) or by path; a relative dataset path is relative to ``ROOT``."""
    path = Path(name_or_path)
    if not path.suffix:
        path = ROOT / "configs" / f"{name_or_path}.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    dataset = cfg.get("task", {}).get("dataset")
    if dataset and not Path(dataset).is_absolute():
        cfg["task"]["dataset"] = str(ROOT / dataset)
    return cfg
