"""Manifests: every run directory records exactly what produced it."""

import hashlib
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path

from selfimprove.config import ROOT


def _git(args, cwd):
    try:
        return subprocess.check_output(["git", *args], cwd=cwd, text=True, stderr=subprocess.DEVNULL).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def sha256(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def changed_since(commit, paths):
    """Whether any of ``paths`` (relative to ``ROOT``) differs now, committed or not, from ``commit``;
    an unknown commit counts as changed."""
    command = ["git", "diff", "--quiet", str(commit), "--", *paths]
    return subprocess.call(command, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) != 0


def manifest(config=None, files=None):
    """Collect code versions, inputs, and machine information."""
    import numpy
    import torch

    return {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": socket.gethostname(),
        "command": sys.argv,
        "commit": _git(["rev-parse", "HEAD"], ROOT),
        "uncommitted_changes": bool(_git(["status", "--porcelain", "--untracked-files=no", "--", "."], ROOT)),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": numpy.__version__,
        "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "config": config,
        "files": {str(p): sha256(p) for p in (files or []) if Path(p).is_file()},
    }
