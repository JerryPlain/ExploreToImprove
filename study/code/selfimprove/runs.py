"""One directory per run, with everything the run produced.

    runs/<task>/<experiment>/<run_id>/        full runs: the numbers of the study come from these
    runs_debug/<task>/<experiment>/<run_id>/  debug runs: checking a step at a small scale; never reported

Both folders lie next to this package and are not tracked by git. Every run directory has the same
layout:

    manifest.json   code version, inputs with hashes, command, machine
    config.yaml     the exact configuration used
    metrics.json    headline numbers
    tables/         per-episode or per-branch results (csv)
    figures/        plots (pdf)
    videos/         rendered episodes (mp4)
    data/           everything large: initial states, episodes, branch transitions, checkpoints

``run_id`` is ``<YYYY-MM-DD>_<tag>``; a debug run also has the time of day, because debug runs are
repeated often.
"""

import json
import re
import time
from pathlib import Path

import pandas as pd
import yaml

from selfimprove.config import ROOT
from selfimprove.provenance import manifest

RUNS_ROOT = ROOT / "runs"
DEBUG_RUNS_ROOT = ROOT / "runs_debug"


class Run:
    def __init__(self, task, experiment, tag, config, inputs=(), debug=False):
        """Create the directory of a new run and write its manifest and config."""
        self.experiment = experiment
        if debug:
            self.id = f"{time.strftime('%Y-%m-%d_%H%M%S')}_{tag}"
            self.dir = DEBUG_RUNS_ROOT / task / experiment / self.id
        else:
            self.id = f"{time.strftime('%Y-%m-%d')}_{tag}"
            self.dir = RUNS_ROOT / task / experiment / self.id
        if self.dir.exists():
            raise FileExistsError(f"{self.dir} exists; choose another tag")
        self.data = self.dir / "data"
        for d in (self.dir / "tables", self.dir / "figures", self.data):
            d.mkdir(parents=True)
        (self.dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        info = manifest(config=None, files=inputs)
        info.update(task=task, experiment=experiment, run_id=self.id, debug=debug)
        (self.dir / "manifest.json").write_text(json.dumps(info, indent=2, default=str))

    @classmethod
    def reopen(cls, run_dir):
        """An existing run, to continue it (a training that was stopped). Each continuation is added
        to the manifest under ``continued``."""
        run = cls.__new__(cls)
        run.dir = Path(run_dir)
        run.data, run.id, run.experiment = run.dir / "data", run.dir.name, run.dir.parent.name
        path = run.dir / "manifest.json"
        info = json.loads(path.read_text())
        info.setdefault("continued", []).append(manifest())
        path.write_text(json.dumps(info, indent=2, default=str))
        return run

    def save_metrics(self, metrics):
        path = self.dir / "metrics.json"
        path.write_text(json.dumps(metrics, indent=2, default=float))
        return path

    def save_table(self, name, frame):
        """Save a pandas DataFrame as tables/<name>.csv."""
        path = self.dir / "tables" / f"{name}.csv"
        frame.to_csv(path, index=False)
        return path

    def figure(self, name):
        """Path for figures/<name>.pdf."""
        return self.dir / "figures" / f"{name}.pdf"


def episodes_table(run_dir, first_only=True):
    """The episode table of a rollout run; ``first_only`` keeps the first episode of each initial state.

    Runs with ``--repeats`` have several episodes per initial state (column ``repeat``); failures to
    branch from, and data to train on, come from the first one. Tables without that column have one
    episode per initial state.
    """
    table = pd.read_csv(Path(run_dir) / "tables" / "episodes.csv")
    if "repeat" not in table:
        table["repeat"] = 0
    return table[table.repeat == 0].reset_index(drop=True) if first_only else table


def find_run(parent, tag):
    """The one run directory under ``parent`` tagged exactly ``tag`` (run ids are ``<date>_<tag>`` or
    ``<date>_<HHMMSS>_<tag>``); a tag that ends with another tag (``test_r0_soe_s233`` and
    ``r0_soe_s233``) must not match it."""
    parent = Path(parent)
    pattern = re.compile(r"\d{4}-\d{2}-\d{2}(_\d{6})?_" + re.escape(tag))
    found = sorted(p for p in parent.glob(f"*_{tag}") if pattern.fullmatch(p.name))
    if len(found) != 1:
        raise FileNotFoundError(f"expected one run tagged {tag} in {parent}, found {[p.name for p in found]}")
    return found[0]
