"""Chapter 16's runs: the lab's GPT at d = 64, h = 4, N = 2, T = 64 with grouped or windowed attention in every block,
trained with chapter 15's grid recipe (1,500 steps of 16 windows, about 35 s a run) on the base corpus.

run(seed, groups=4, window=None) is cached (lab.runcache) and trains in a pinned subprocess; later calls only read.
"""
import inspect
import json
import sys
from pathlib import Path

from lab import modern
from lab.gpt import GPT, GPTConfig, init_weights
from lab.modern import GroupedAttention
from lab.runcache import ROOT, cached_run, fingerprint

HERE = Path(__file__).resolve().parent
CFG = GPTConfig(528, 64, 4, 2, 64)
STEPS, BATCH, LR, WARMUP = 1500, 16, 2e-3, 100


def build(cfg, groups, window=None):
    """A lab GPT whose attention is GroupedAttention(cfg, groups, window) in every block."""
    model = GPT(cfg)
    for block in model.blocks:
        block.attention = GroupedAttention(cfg, groups, window)
        block.attention.apply(init_weights)
    return model


def run(seed=1, groups=4, window=None):
    """The run's record: groups, window, seed, parameters, val on every token, seconds, curve."""
    lab = ROOT / "code" / "lab"
    key = fingerprint(HERE / "attn.py", HERE / "attn_run.py", inspect.getsource(modern.GroupedAttention),
                      inspect.getsource(modern.band_mask), *(lab / f for f in ("gpt.py", "base_model.py", "corpus.py",
                                                                             "schedules.py")))
    stem = f"lm16-g{groups}-w{window}-seed{seed}-{key}"
    command = [sys.executable, str(HERE / "attn_run.py"), str(groups), str(window), str(seed), stem]
    cache = cached_run(stem, command, outputs=(".json",))
    return json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))
