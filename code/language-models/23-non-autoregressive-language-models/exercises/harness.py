"""Chapter 23's runs, each trained once in a pinned subprocess (lab.runcache) and read back
by the steps.

nar   chapter 22's main encoder trained on to fill continuations masked at any rate
      (nar.corrupt): windows of 48 tokens, 16 a step, AdamW at 1e-3. Options: the steps,
      and the noise, the mask or random tokens.

The records hold the curves; the weights stay in the local cache, never published.
"""
import importlib.util
import inspect
import json
import sys
from pathlib import Path

import torch
from lab import gpt
from lab.runcache import ROOT, cache_dir, cached_run, fingerprint

HERE = Path(__file__).resolve().parent
CH22 = ROOT / "code" / "language-models" / "22-encoder-models" / "exercises"
MAIN = {"steps": 2000, "noise": "mask"}


def ch22():
    """Chapter 22's harness, loaded under its own name (both chapters have a harness.py)."""
    spec = importlib.util.spec_from_file_location("harness22", CH22 / "harness.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _key():
    lab = ROOT / "code" / "lab"
    files = [lab / name for name in ("gpt.py", "corpus.py", "base_model.py")]
    mine = [HERE / name for name in ("harness.py", "harness_run.py", "nar.py")]
    return fingerprint(*mine, *files, inspect.getsource(gpt), ch22()._key())


def _run(kind, options):
    spec = json.dumps(options, sort_keys=True)
    stem = f"lm23-{kind}-{fingerprint(spec)}-{_key()}"
    cached_run(stem, [sys.executable, str(HERE / "harness_run.py"), kind, spec, stem])
    return cache_dir() / stem


def nar(**options) -> dict:
    record = _run("nar", {**MAIN, **options}).with_suffix(".json")
    return json.loads(record.read_text(encoding="utf8"))


def nar_model(**options):
    """The trained parallel decoder, ready to read."""
    from lab.base_model import base_model

    model = base_model("base")[0]
    for block in model.blocks:
        block.attention.future.zero_()
    weights = _run("nar", {**MAIN, **options}).with_suffix(".pt")
    model.load_state_dict(torch.load(weights, weights_only=True))
    return model.eval()
