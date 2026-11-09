"""Chapter 17's models and runs: the lab's GPT at d = 64, h = 4, N = 2, T = 64 with
another mixer in place of attention, trained with chapter 15's grid recipe on the base
corpus. The recurrent kinds have no position table.

run(seed, kind) is cached (lab.runcache): the record as JSON and the weights as .pt,
kept locally and never published.
"""
import json
import sys
from pathlib import Path

import torch
from lab.gpt import GPT, GPTConfig, init_weights
from lab.runcache import cached_run, fingerprint

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from mixers import RWKV, SSM, Selective  # noqa: E402

CFG = GPTConfig(528, 64, 4, 2, 64)
STEPS, BATCH, LR, WARMUP = 1500, 16, 2e-3, 100
MIXERS = {"attention": (None, None), "ssm": (SSM, SSM),
          "selective": (Selective, Selective), "rwkv": (RWKV, RWKV),
          "hybrid": (Selective, None)}  # None keeps the lab's attention


class AltGPT(GPT):
    """The lab's GPT with MIXERS[kind] in its blocks (None keeps attention)."""

    def __init__(self, cfg, kind):
        super().__init__(cfg)
        self.kind = kind
        for block, make in zip(self.blocks, MIXERS[kind], strict=True):
            if make is not None:
                block.attention = make(cfg.d)
                block.attention.apply(init_weights)
        if all(make is not None for make in MIXERS[kind]):
            del self.position  # order comes from the recurrence

    def features(self, ids):
        x = self.token(ids)
        if hasattr(self, "position"):
            x = x + self.position(torch.arange(ids.shape[1]))
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


class Streamer:
    """A recurrent AltGPT fed one token at a time; each block keeps its state."""

    def __init__(self, model):
        self.model = model
        self.reset()

    def reset(self):
        self.states = [block.attention.start(1) for block in self.model.blocks]

    @torch.no_grad()
    def next_logits(self, token):
        x = self.model.token(torch.tensor([token]))
        for i, block in enumerate(self.model.blocks):
            y, self.states[i] = block.attention.step(block.norm1(x), self.states[i])
            x = x + y
            x = x + block.feed_forward(block.norm2(x))
        return self.model.head(self.model.norm(x))[0]


def run(seed=1, kind="attention"):
    """The record: kind, seed, parameters, val, seconds, curve. Weights in <stem>.pt."""
    lab = Path(__file__).resolve().parents[3] / "lab"
    frozen = (lab / f for f in ("gpt.py", "base_model.py", "corpus.py", "schedules.py"))
    key = fingerprint(HERE / "alt.py", HERE / "alt_run.py", HERE / "mixers.py", *frozen)
    stem = f"lm17-{kind}-seed{seed}-{key}"
    command = [sys.executable, str(HERE / "alt_run.py"), kind, str(seed), stem]
    cache = cached_run(stem, command, outputs=(".json", ".pt"))
    return json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))


def trained(seed=1, kind="selective"):
    """The trained model of run(seed, kind)."""
    run(seed, kind)
    from lab.runcache import cache_dir

    stem = next(cache_dir().glob(f"lm17-{kind}-seed{seed}-*.pt")).stem
    model = AltGPT(CFG, kind)
    model.load_state_dict(torch.load(cache_dir() / f"{stem}.pt"))
    return model.eval()
