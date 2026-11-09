"""Chapter 28's runs, each trained once in a pinned subprocess (lab.runcache) and read back by the steps.

short   the full design at T = 128 from scratch, 300 steps of 32 needle windows, the needle anywhere: the model the
        truncation baseline and the retrieval design use
long    one design at a document length L, started from the short model of the same seed, trained on documents with
        the needle near the start: by default 400 steps of 16 documents of 512 tokens

Every run trains with needle_loss at a constant learning rate of 3e-3, as chapter 21's did, and records recall on
300 fixed test documents at 256, 512 and 1,024 tokens, a curve, its seconds and its parameters. The weights stay in
the local cache, never published.
"""
import inspect
import json
import sys
from pathlib import Path

import torch
from lab import modern
from lab.runcache import ROOT, cache_dir, cached_run, fingerprint

HERE = Path(__file__).resolve().parent
SHORT = {"T": 128, "steps": 300, "batch": 32}
LONG = {"L": 512, "steps": 400, "batch": 16}
LENGTHS = (256, 512, 1024)
SEEDS = (1, 2)


def _key():
    lab = ROOT / "code" / "lab"
    chapters = ROOT / "code" / "language-models"
    parts = [inspect.getsource(getattr(modern, name)) for name in (
        "GroupedAttention", "rotary", "RotaryAttention", "ModernConfig", "ModernGPT")]
    files = [lab / name for name in ("gpt.py", "corpus.py", "needle.py")]
    earlier = [chapters / "21-long-context/exercises/longctx.py",
               chapters / "17-attention-alternatives/exercises/mixers.py"]
    mine = [HERE / f"{name}.py" for name in ("harness", "harness_run", "project")]
    return fingerprint(*mine, *earlier, *files, *parts)


def _run(kind, design, seed, **plan):
    spec = json.dumps({"kind": kind, "design": design, "seed": seed, **plan}, sort_keys=True)
    stem = f"lm28-{kind}-{design}-s{seed}-{fingerprint(spec)}-{_key()}"
    cached_run(stem, [sys.executable, str(HERE / "harness_run.py"), spec, stem], outputs=(".json", ".pt"))
    return cache_dir() / stem


def short(seed=1) -> dict:
    """The short model's record."""
    path = _run("short", "full", seed, **SHORT)
    return json.loads(path.with_suffix(".json").read_text(encoding="utf8"))


def long(design, seed=1, **plan) -> dict:
    """One design's record after training on long documents."""
    path = _run("long", design, seed, **{**LONG, **plan})
    return json.loads(path.with_suffix(".json").read_text(encoding="utf8"))


def weights(kind, design="full", seed=1, **plan) -> dict:
    """A run's state dict, from the local cache."""
    plan = {**(SHORT if kind == "short" else LONG), **plan}
    return torch.load(_run(kind, design, seed, **plan).with_suffix(".pt"), weights_only=True)


def model(kind, design="full", seed=1, **plan):
    """A run's trained model, ready to read documents of up to 1,024 tokens."""
    sys.path.insert(0, str(HERE))
    from project import build

    net = build(design, max(LENGTHS))
    net.load_state_dict(weights(kind, design, seed, **plan))
    return net.eval()
