"""Shared by the chapter 26 exercises: the steps' product module, the two versions'
solve rates, and the test of s06 run once."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import product  # noqa: E402
from lab import expsim  # noqa: E402

OLD, NEW = product.solve_rates(), product.solve_rates(turns=3)
TEST = range(product.LAUNCH, product.WEEKS)


def run_test(salt="assistant-v2", seed=0, **kw):
    """The s06 test: (per-user sums over the test weeks, arm, segment), eligible users."""
    arm = expsim.assign(np.arange(product.USERS), salt)
    conv, people = product.simulate(OLD, NEW, arm=arm, seed=seed, **kw)
    who = np.flatnonzero(people["eligible"])
    s = {k: product.per_user(conv, k, TEST)[who]
         for k in ("ups", "rated", "solved", "messages")}
    s["conversations"] = product.per_user(conv, None, TEST)[who]
    return s, arm[who], people["seller"][who], conv, people
