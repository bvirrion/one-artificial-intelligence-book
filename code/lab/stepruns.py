"""A step's long training, run once (Book 13): train(name, *args) from the step's own text.

A step that trains defines train(name, *args), returning a dict of tensors, lists and numbers, and
puts it above the line "# The training runs". trained(__file__, name, *args) runs that part of
the file in a pinned child process (lab.runcache.cached_run), keeps the result in the cache under
a fingerprint of the text from "def train(" on (so later steps that keep the same function share
the run, whatever their docstring and imports), of the lab modules the text imports, and of the
arguments, and returns it.
"""
import json
import re
import sys
from pathlib import Path

import torch

from lab.runcache import atomic_save, cached_run, fingerprint

MARK = "\n# The training runs"
LAB = Path(__file__).resolve().parent


def lab_modules(text, seen=None):
    """The lab files a text imports, and the ones they import, sorted."""
    seen = set() if seen is None else seen
    for name in re.findall(r"^\s*(?:from lab\.(\w+)|from lab import ([\w, ]+)|import lab\.(\w+))",
                           text, flags=re.M):
        for part in ",".join(name).split(","):
            path = LAB / f"{part.strip()}.py"
            if part.strip() and path.exists() and path not in seen:
                seen.add(path)
                lab_modules(path.read_text(encoding="utf8"), seen)
    return sorted(seen)


def trained(step, name, *args):
    """What train(name, *args) in step's text above MARK returns, computed once and cached."""
    step = Path(step).resolve()
    above = step.read_text(encoding="utf8").split(MARK)[0]
    code = above[above.find("\ndef train("):]
    chapter = step.parents[1].name
    stem = f"gii-{chapter[:2]}-{name}-" + fingerprint(code, *lab_modules(above), name, args)
    command = [sys.executable, "-m", "lab.stepruns", str(step), stem, name, json.dumps(args)]
    cache = cached_run(stem, command, (".pt",))
    return torch.load(cache / f"{stem}.pt", weights_only=True)


if __name__ == "__main__":
    step, stem, name, args = Path(sys.argv[1]), sys.argv[2], sys.argv[3], json.loads(sys.argv[4])
    namespace = {"__name__": "training", "__file__": str(step)}
    exec(step.read_text(encoding="utf8").split(MARK)[0], namespace)
    from lab.runcache import cache_dir
    atomic_save(namespace["train"](name, *args), cache_dir() / f"{stem}.pt")
