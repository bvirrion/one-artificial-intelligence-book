"""Exercise 8: the largest share of long shots a researcher can take if, with 95% chance,
every two-year window must hold at least one result of either kind."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from ideas import Idea, career  # noqa: E402

SAFE, LONG = Idea(prior=0.3), Idea(prior=0.03, value=15)
for share in (0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0):
    done = career(SAFE, years=4000, other=(share, LONG))
    windows = done.reshape(-1, 2).sum(axis=1)
    print(f"long shots {share:4.0%}: value a year {done.mean():.2f}, "
          f"two-year windows with nothing {np.mean(windows == 0):.1%}")
