"""Measured data for chapter 13's chart of interference: the longest gap between two tokens of the chat requests in
each window of 250 ms, served alone and with the documents of s02 on one engine. The trace is s02's. Not run by
tools/figdata.sh: its digits depend on the machine and on its load. About 45 seconds."""
import os
import platform
from pathlib import Path

import numpy as np
import torch
from lab.base_model import base_model
from lab.pyengine import PyEngine
from lab.servesim import Continuous
from lab.trace import poisson_trace

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name
SECONDS, WINDOW = 20.0, 0.25


def worst_gaps(records):
    """Per window, the longest gap that ends in it, in milliseconds, over the chat requests; nan where none does."""
    worst = np.full(int(SECONDS / WINDOW), np.nan)
    for r in records:
        if r.tenant == 0:
            for end, gap in zip(r.times[1:], np.diff(r.times), strict=True):
                w = int(end / WINDOW)
                if w < len(worst):
                    worst[w] = np.nanmax([worst[w], 1000 * gap])
    return worst


def main():
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    model, _ = base_model()
    chats = poisson_trace(8.0, SECONDS, prompt=(8, 16), output=(64, 96), seed=1, block=128)
    documents = poisson_trace(16.0, SECONDS, prompt=112, output=(4, 8), seed=2, block=128, tenant=1)
    alone = worst_gaps(PyEngine(model, 8, Continuous()).run(chats))
    mixed = worst_gaps(PyEngine(model, 8, Continuous()).run(sorted(chats + documents, key=lambda r: r.t)))
    (OUT / "measured_itl.csv").write_text("t,alone_ms,mixed_ms\n" + "".join(
        f"{WINDOW * (w + 0.5):.3f},{a:.3f},{m:.3f}\n" for w, (a, m) in enumerate(zip(alone, mixed, strict=True))))
    (OUT / "measured_itl.meta").write_text(
        f"machine {platform.processor() or platform.machine()}; one core by sched_setaffinity; "
        f"torch {torch.__version__}\n")


if __name__ == "__main__":
    main()
