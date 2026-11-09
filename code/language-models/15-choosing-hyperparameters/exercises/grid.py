"""Chapter 15's grid: one configuration of the lab's GPT, trained once per seed on the base corpus, about 30 s a run.

run(seed=1, **changes) changes the grid's point P: d, heads, layers, ff_mult, vocab or lr. Runs are cached
(lab.runcache) in pinned subprocesses; later calls only read. A vocabulary other than 512 retokenises the corpus with
the first merges of merges(2048), which the frozen BPE trains on the sample, the text the 512 merges came from.
"""
import inspect
import json
import sys
from pathlib import Path

from lab import tokenizer
from lab.runcache import ROOT, cached_run, fingerprint

HERE = Path(__file__).resolve().parent
P = {"d": 64, "heads": 2, "layers": 2, "ff_mult": 4, "vocab": 512, "lr": 2e-3}
STEPS, BATCH, BLOCK, WARMUP = 1500, 16, 64, 100
LAB = [ROOT / "code" / "lab" / name for name in ("gpt.py", "base_model.py", "corpus.py", "schedules.py", "chat.py")]


def merges(vocab):
    """The first vocab - 256 merges of the frozen BPE trained to 2048 on the sample."""
    stem = f"lm15-merges2048-{fingerprint(HERE / 'merges_run.py', inspect.getsource(tokenizer), *LAB)}"
    command = [sys.executable, str(HERE / "merges_run.py"), stem]
    cache = cached_run(stem, command, outputs=(".json",))
    return [tuple(p) for p in json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))][: vocab - 256]


def point(**changes):
    unknown = set(changes) - set(P)
    if unknown:
        raise TypeError(f"no such hyperparameter: {sorted(unknown)}")
    return {**P, **changes}


def run(seed=1, **changes):
    """The run's record: config, seed, parameters, non-embedding parameters, val, seconds, val_chars, curve."""
    config = point(**changes)
    key = fingerprint(HERE / "grid.py", HERE / "grid_run.py", inspect.getsource(tokenizer), *LAB)
    name = "-".join(f"{k}{v}" for k, v in config.items())
    stem = f"lm15-{name}-seed{seed}-{key}"
    command = [sys.executable, str(HERE / "grid_run.py"), json.dumps(config), str(seed), stem]
    cache = cached_run(stem, command, outputs=(".json",))
    return json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))
