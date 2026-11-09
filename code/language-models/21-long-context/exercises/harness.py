"""Chapter 21's runs: one short model, then each attention design trained on from it at a long window.

short   the full design at T = 64, 300 steps of 32 needle windows from seed 1: it learns to read a needle anywhere
        in its window
long    one design at T = 512 (or another T), started from the short model's weights, 400 steps of 16 needle windows

Every run trains on needle windows (lab.needle) with needle_loss, at a constant learning rate of 3e-3, in a pinned
subprocess (lab.runcache), and returns a record: recall during training, recall on 400 fixed test windows with each
needle's distance back, recall at eleven fixed depths, and the loss on plain validation prose at every position.
The weights stay in the local cache, never published.
"""
import inspect
import json
import sys
from itertools import pairwise
from pathlib import Path

import torch
from lab import modern
from lab.runcache import ROOT, cached_run, fingerprint

HERE = Path(__file__).resolve().parent
SHORT = {"T": 64, "steps": 300, "batch": 32, "seed": 1}
LONG = {"T": 512, "steps": 400, "batch": 16}
DEPTHS = [i / 10 for i in range(11)]


def _key():
    lab = ROOT / "code" / "lab"
    parts = [inspect.getsource(getattr(modern, name)) for name in (
        "GroupedAttention", "rotary", "RotaryAttention", "ModernConfig", "ModernGPT")]
    files = [lab / name for name in ("gpt.py", "corpus.py", "needle.py")]
    return fingerprint(HERE / "harness.py", HERE / "harness_run.py", HERE / "longctx.py", *files, *parts)


def _run(kind, design, T):
    stem = f"lm21-{kind}-{design}-T{T}-{_key()}"
    command = [sys.executable, str(HERE / "harness_run.py"), kind, design, str(T), stem]
    cache = cached_run(stem, command, outputs=(".json", ".pt"))
    return cache / stem


def short() -> dict:
    """The short model's record."""
    return json.loads(_run("short", "full", SHORT["T"]).with_suffix(".json").read_text(encoding="utf8"))


def long(design, T=LONG["T"]) -> dict:
    """One design's record after training on from the short model at window T."""
    return json.loads(_run("long", design, T).with_suffix(".json").read_text(encoding="utf8"))


def weights(kind, design="full", T=None) -> dict:
    """A run's state dict, from the local cache."""
    T = T or (SHORT["T"] if kind == "short" else LONG["T"])
    return torch.load(_run(kind, design, T).with_suffix(".pt"), weights_only=True)


def recall_by_back(record, edges=(0, 64, 128, 256, 512)) -> list:
    """Recall of the test windows whose needle lies in each band [a, b) of distance back."""
    out = []
    for a, b in pairwise(edges):
        hit = [h for h, k in zip(record["hits"], record["back"], strict=True) if a <= k < b]
        out.append(sum(hit) / len(hit) if hit else None)
    return out
