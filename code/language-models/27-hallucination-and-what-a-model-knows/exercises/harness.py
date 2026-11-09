"""Chapter 27's runs, each trained once in a pinned subprocess (lab.runcache) and read back
by the steps.

world   a SMALL GPT trained from scratch on the early text of the closed world (biographies
        as of 1970), with the small tier's recipe. Options: the steps.
update  the world model trained further on the late text (the movers' biographies after
        1975), alone ("late") or mixed half and half with the early text ("replay").
        Options: the mix, the steps.

The records hold the curves; the weights stay in the local cache.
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
DEFAULTS = {"world": {"steps": 5000}, "update": {"mix": "late", "steps": 600}}


def _key():
    lab = ROOT / "code" / "lab"
    names = ("gpt.py", "base_model.py", "corpus.py", "schedules.py", "tokenizer.py",
             "chat.py")
    mine = [HERE / f"{name}.py" for name in ("harness", "harness_run", "world")]
    return fingerprint(*mine, *[lab / name for name in names], inspect.getsource(gpt))


def _run(kind, options):
    spec = json.dumps({**DEFAULTS[kind], **options}, sort_keys=True)
    stem = f"lm27-{kind}-{fingerprint(spec)}-{_key()}"
    cached_run(stem, [sys.executable, str(HERE / "harness_run.py"), kind, spec, stem])
    return cache_dir() / stem


def record(kind, **options) -> dict:
    return json.loads(_run(kind, options).with_suffix(".json").read_text(encoding="utf8"))


def model(kind="world", **options):
    """The trained model of a run, ready to read."""
    net = gpt.GPT(SMALL)
    weights = torch.load(_run(kind, options).with_suffix(".pt"), weights_only=True)
    net.load_state_dict(weights)
    return net.eval()
