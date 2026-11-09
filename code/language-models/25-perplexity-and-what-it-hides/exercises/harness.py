"""Chapter 25's runs, each trained once in a pinned subprocess (lab.runcache) and read back
by the steps.

pair   two SMALL GPTs with the same validation loss. The specialist trains with the small
       tier's recipe on the training text without one domain; the generalist trains on all
       of it, for the number of steps, found by bisection, whose full validation loss comes
       closest to the specialist's. Options: the domain left out.

The records hold the searches; the weights stay in the local cache, never published.
"""
import inspect
import json
import sys
from pathlib import Path

import torch
from lab import gpt
from lab.base_model import SMALL
from lab.runcache import ROOT, cache_dir, cached_run, fingerprint

HERE = Path(__file__).resolve().parent
MAIN = {"without": "biology"}


def _key():
    lab = ROOT / "code" / "lab"
    names = ("gpt.py", "base_model.py", "corpus.py", "schedules.py")
    files = [lab / name for name in names]
    mine = [HERE / name for name in ("harness.py", "harness_run.py")]
    return fingerprint(*mine, *files, inspect.getsource(gpt))


def _run(kind, options):
    spec = json.dumps(options, sort_keys=True)
    stem = f"lm25-{kind}-{fingerprint(spec)}-{_key()}"
    cached_run(stem, [sys.executable, str(HERE / "harness_run.py"), kind, spec, stem])
    return cache_dir() / stem


def pair(**options) -> dict:
    record = _run("pair", {**MAIN, **options}).with_suffix(".json")
    return json.loads(record.read_text(encoding="utf8"))


def pair_models(**options):
    """(generalist, specialist), ready to read."""
    path = _run("pair", {**MAIN, **options}).with_suffix(".pt")
    weights = torch.load(path, weights_only=True)
    models = []
    for name in ("generalist", "specialist"):
        model = gpt.GPT(SMALL)
        model.load_state_dict(weights[name])
        models.append(model.eval())
    return tuple(models)
