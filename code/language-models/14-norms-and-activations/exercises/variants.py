"""Chapter 14's variants of the lab's GPT, each changing one part, and their cached runs at the small tier's recipe.

run(variant, seed) trains once per (variant, seed), in a pinned subprocess (lab.runcache), and later calls only read.
"""
import inspect
import json
import sys
from pathlib import Path

from lab import modern
from lab.gpt import GPT, init_weights
from lab.modern import RMSNorm, SwiGLU, swiglu_hidden, tie_head
from lab.runcache import ROOT, cached_run, fingerprint

VARIANTS = ("gpt", "rmsnorm", "swiglu_wide", "swiglu", "tied", "all")
HERE = Path(__file__).resolve().parent


def build(variant, cfg):
    """A lab GPT with one part changed. Call after torch.manual_seed: the new parts draw after the old ones."""
    model = GPT(cfg)
    if variant in ("rmsnorm", "all"):
        for block in model.blocks:
            block.norm1, block.norm2 = RMSNorm(cfg.d), RMSNorm(cfg.d)
        model.norm = RMSNorm(cfg.d)
    if variant in ("swiglu", "swiglu_wide", "all"):
        hidden = cfg.ff_mult * cfg.d if variant == "swiglu_wide" else swiglu_hidden(cfg.d, cfg.ff_mult)
        for block in model.blocks:
            block.feed_forward = SwiGLU(cfg.d, hidden)
            block.feed_forward.apply(init_weights)
    if variant in ("tied", "all"):
        tie_head(model)
    return model


def _key():
    lab = ROOT / "code" / "lab"
    parts = [inspect.getsource(f) for f in (modern.RMSNorm, modern.SwiGLU, modern.swiglu_hidden, modern.tie_head)]
    files = [lab / name for name in ("gpt.py", "base_model.py", "corpus.py", "schedules.py")]
    return fingerprint(HERE / "variants.py", HERE / "variant_run.py", *files, *parts)


def run(variant, seed):
    """The run's record: variant, seed, parameters, val on every token, seconds of training, digest, curve."""
    stem = f"lm14-{variant}-seed{seed}-{_key()}"
    command = [sys.executable, str(HERE / "variant_run.py"), variant, str(seed), stem]
    cache = cached_run(stem, command, outputs=(".json",))
    return json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))
