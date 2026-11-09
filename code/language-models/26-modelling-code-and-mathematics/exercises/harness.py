"""Chapter 26's runs, each trained once in a pinned subprocess (lab.runcache) and read back
by the steps.

code   a SMALL GPT trained from scratch with the small tier's recipe on the training part of
       the code sample, encoded by the prose tokeniser ("prose") or by merges trained on the
       code ("code"). Options: the tokeniser.
add    a SMALL GPT trained from scratch on 200,000 addition problems (arith.stream) written
       in one form: "plain", "padded" or "pairs". Options: the form, the steps, the seed.

The records hold the curves and validation losses; the weights stay in the local cache.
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
DEFAULTS = {"code": {"tokeniser": "prose"},
            "add": {"form": "plain", "steps": 3000, "seed": 1}}


def _key():
    lab = ROOT / "code" / "lab"
    names = ("gpt.py", "base_model.py", "corpus.py", "schedules.py", "tokenizer.py")
    mine = [HERE / f"{name}.py" for name in ("harness", "harness_run", "codedata", "arith")]
    return fingerprint(*mine, *[lab / name for name in names], inspect.getsource(gpt))


def _run(kind, options):
    spec = json.dumps({**DEFAULTS[kind], **options}, sort_keys=True)
    stem = f"lm26-{kind}-{fingerprint(spec)}-{_key()}"
    cached_run(stem, [sys.executable, str(HERE / "harness_run.py"), kind, spec, stem])
    return cache_dir() / stem


def record(kind, **options) -> dict:
    return json.loads(_run(kind, options).with_suffix(".json").read_text(encoding="utf8"))


def model(kind, **options):
    """The trained model of a run, ready to read."""
    net = gpt.GPT(SMALL)
    weights = torch.load(_run(kind, options).with_suffix(".pt"), weights_only=True)
    net.load_state_dict(weights)
    return net.eval()
