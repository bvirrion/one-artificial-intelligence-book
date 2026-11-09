"""Chapter 24's runs, each trained once in a pinned subprocess (lab.runcache) and read back
by the steps.

chat   a SMALL GPT trained from scratch on 4,096 toy dialogues (dialogues.make, seed 1)
       rendered by template.render with the run's switches; 64 dialogues a step, padded
       with <|pad|>, the loss on every position but the padding. Options: the steps, and
       the template's space, end and begins.

The records hold the curves; the weights stay in the local cache, never published.
"""
import inspect
import json
import sys
from pathlib import Path

import torch
from lab import gpt
from lab.runcache import ROOT, cache_dir, cached_run, fingerprint

HERE = Path(__file__).resolve().parent
MAIN = {"steps": 1500, "space": False, "end": True, "begins": 1}


def _key():
    lab = ROOT / "code" / "lab"
    files = [lab / name for name in ("gpt.py", "chat.py", "base_model.py")]
    mine = [HERE / name for name in ("harness.py", "harness_run.py", "dialogues.py", "template.py")]
    return fingerprint(*mine, *files, inspect.getsource(gpt))


def _run(kind, options):
    spec = json.dumps(options, sort_keys=True)
    stem = f"lm24-{kind}-{fingerprint(spec)}-{_key()}"
    cached_run(stem, [sys.executable, str(HERE / "harness_run.py"), kind, spec, stem])
    return cache_dir() / stem


def chat(**options) -> dict:
    record = _run("chat", {**MAIN, **options}).with_suffix(".json")
    return json.loads(record.read_text(encoding="utf8"))


def chat_model(**options):
    """The trained chat model, ready to read."""
    from lab.base_model import SMALL

    model = gpt.GPT(SMALL)
    weights = _run("chat", {**MAIN, **options}).with_suffix(".pt")
    model.load_state_dict(torch.load(weights, weights_only=True))
    return model.eval()
