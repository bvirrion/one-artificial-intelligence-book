"""Exercise 4: the share held out, from 0.02 to 0.50, at 26 weeks: the interval's half-width,
the power to see 0.08, and the tickets the held-out customers send that the assistant would
have answered; 50 draws of the desk each."""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from desk import EFFECT, LAUNCH, desk  # noqa: E402
from lab.evalstats import unpaired_diff  # noqa: E402

for share in (0.02, 0.05, 0.10, 0.20, 0.50):
    se, forgone = [], []
    for seed in range(50):
        tickets, joined, held = desk(share=share, seed=seed)
        known = joined < LAUNCH
        rate = tickets[known, LAUNCH:LAUNCH + 26].sum(1) / 26
        holdout = rate[held[known]]
        se.append(unpaired_diff(rate[~held[known]], holdout).interval.se / holdout.mean())
        forgone.append(EFFECT * holdout.sum())  # tickets a week the holdout costs
    s = np.mean(se)
    power = norm.sf(1.96 - EFFECT / s)
    print(f"held out {share:.2f}: half-width {1.96 * s:.3f}, power {power:.2f}, "
          f"{np.mean(forgone):5.1f} tickets a week forgone")
