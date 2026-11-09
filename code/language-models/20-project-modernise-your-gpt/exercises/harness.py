"""Chapter 20's harness: the lab's GPT at d = 64, h = 4, N = 2, T = 64 with any set of modern changes, one cached
run per (changes, seed, recipe).

run(changes, seed) trains in a pinned subprocess (lab.runcache) and returns the record: validation loss on every
token of the validation split, the loss on ten fixed random subsets of 32 windows, seconds, parameters and the curve.
The weights are kept in the local cache, never published. "redraw" is the null change: it draws one number before the
model is built, so the initial weights differ and nothing else does.
"""
import inspect
import json
import statistics
import sys
from pathlib import Path

from lab import modern
from lab.base_model import TIERS, TrainRecipe
from lab.modern import ModernConfig
from lab.runcache import ROOT, cached_run, fingerprint

HERE = Path(__file__).resolve().parent
CHANGES = {
    "rmsnorm": {"norm": "rms"}, "swiglu": {"ff": "swiglu"}, "tie": {"tie": True},
    "rope": {"position": "rotary"}, "gqa": {"groups": 2},
}
RECIPES = {
    "grid": TrainRecipe(steps=1500, batch_size=16, lr=2e-3, warmup=100),  # chapter 15's, about 30 s
    "small": TIERS["small"][1],  # 5,000 steps, the small tier's
}
SEEDS = (1, 2, 3)


def config(changes) -> ModernConfig:
    unknown = set(changes) - set(CHANGES) - {"redraw"}
    if unknown:
        raise KeyError(f"no such change: {sorted(unknown)}")
    choices = {k: v for c in changes if c in CHANGES for k, v in CHANGES[c].items()}
    return ModernConfig(528, 64, 4, 2, 64, **choices)


def _key():
    lab = ROOT / "code" / "lab"
    parts = [inspect.getsource(getattr(modern, name)) for name in (
        "RMSNorm", "SwiGLU", "swiglu_hidden", "tie_head", "band_mask", "GroupedAttention", "rotary",
        "RotaryAttention", "ModernConfig", "ModernGPT")]
    files = [lab / name for name in ("gpt.py", "base_model.py", "corpus.py", "schedules.py")]
    return fingerprint(HERE / "harness.py", HERE / "harness_run.py", *files, *parts)


def name(changes) -> str:
    return "+".join(sorted(changes)) or "plain"


def run(changes=(), seed=1, recipe="grid") -> dict:
    config(changes)  # fail before training on an unknown change
    stem = f"lm20-{recipe}-{name(changes)}-seed{seed}-{_key()}"
    command = [sys.executable, str(HERE / "harness_run.py"), json.dumps(sorted(changes)), str(seed), recipe, stem]
    cache = cached_run(stem, command, outputs=(".json", ".pt"))
    return json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))


def gains(new, old, seeds=SEEDS, recipe="grid") -> list:
    """Paired by seed: old's loss minus new's, so a gain is positive."""
    return [run(old, s, recipe)["val"] - run(new, s, recipe)["val"] for s in seeds]


def null_gains(seeds=range(1, 11)) -> list:
    """The A/A runs: the null change against the plain model, paired by seed."""
    return gains(("redraw",), (), seeds)


def floor(diffs, k=3) -> float:
    """The accept rule's threshold: twice the standard error of a mean of k paired gains under no change."""
    return 2 * statistics.stdev(diffs) / k**0.5


def accept(gain_list, threshold) -> bool:
    """Keep a change when its mean paired gain over the seeds exceeds the threshold."""
    return statistics.mean(gain_list) > threshold
