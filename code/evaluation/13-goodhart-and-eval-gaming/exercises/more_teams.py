"""Exercise 4: the leaderboard with 5, 20 and 80 teams for 50 rounds, 500 test items."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from board import compete, leader, world  # noqa: E402

print("teams  submissions  leader's test minus population, mean of 10 worlds")
for teams in (5, 20, 80):
    gaps = [leader(b, 50)[1] - leader(b, 50)[3]
            for b in (compete(world(seed), teams=teams) for seed in range(10))]
    print(f"{teams:>5}  {50 * teams:>11}  {np.mean(gaps):+.3f}")
