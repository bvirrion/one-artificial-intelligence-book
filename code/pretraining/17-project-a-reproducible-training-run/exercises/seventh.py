"""Exercise 6: a seventh mutant. The evaluation draws its fixed windows from a seed taken from the clock: does any of
the five checks of steps/s01_goal.py notice?"""
import tempfile
import time
from pathlib import Path

import lab.run
import numpy as np
from lab.run import RunConfig, pretrain
from lab.runcache import cache_dir
from lab.runlog import EvalHook, read_log

RUNS = cache_dir() / "pretraining-17"


class ClockSeeded(EvalHook):
    def __init__(self, data, n_windows, every, seed=0, block_size=64):
        super().__init__(data, n_windows, every, time.perf_counter_ns() % 2**31, block_size)


lab.run.EvalHook = ClockSeeded
SHORT = RunConfig(steps=200, eval_every=50, checkpoint_every=50)
RUNS.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(dir=RUNS) as tmp:
    a, b = pretrain(SHORT, Path(tmp) / "a"), pretrain(SHORT, Path(tmp) / "b")
    va, vb = (read_log(Path(tmp) / n / "log.jsonl")["val"] for n in ("a", "b"))
    seen = ~np.isnan(va)
    print(f"same fingerprint: {a.digest == b.digest}; same held-out loss on every chapter: {a.held_out == b.held_out}")
    print(f"logged 64-window losses equal at {int((va[seen] == vb[seen]).sum())} of {int(seen.sum())} evaluations")
