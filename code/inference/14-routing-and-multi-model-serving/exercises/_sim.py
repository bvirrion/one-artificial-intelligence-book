"""The routers of s09 and the pool of s11, their definitions without their tables, for the exercises and the
problem; and runners on chapter 9's laptop constants and on chapter 13's public ones."""
from pathlib import Path

import numpy as np

STEPS = Path(__file__).resolve().parents[1] / "steps"
LAPTOP = (1.391e-3, 0.2018e-3, 0.0, 0.0743e-3)  # chapter 9's fit of BASE on this laptop (s11 there)


def _load(name, end) -> dict:
    src = (STEPS / name).read_text(encoding="utf8")
    ns: dict = {}
    exec(src[:src.index(end)], ns)
    return ns


def routers() -> dict:
    return _load("s09_consistent_hash.py", "\nd = describe(TRACE)")


def pool() -> dict:
    return _load("s11_pool_size.py", "\nprint(f\"two models")


def p(records, q=99):
    return float(np.percentile([r.first - r.arrival for r in records], q))


def bimodal(rate, seconds=30.0):
    """s05's trace: four short answers to every long one, BASE's block."""
    from lab.trace import poisson_trace
    short = poisson_trace(0.8 * rate, seconds, prompt=(8, 16), output=(8, 16), seed=1, block=128)
    long = poisson_trace(0.2 * rate, seconds, prompt=(8, 16), output=(96, 112), seed=2, block=128)
    return sorted(short + long, key=lambda r: r.t)
