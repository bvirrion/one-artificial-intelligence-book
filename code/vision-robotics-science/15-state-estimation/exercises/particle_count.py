"""Exercise 6: the corridor of s09 over 50 drives, with 30 to 3,000 particles: in how many
drives the estimate at 15 s is within 0.5 m of the truth."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s09_particles import corridor, particle_filter  # noqa: E402

for n in (30, 100, 300, 1000, 3000):
    good = 0
    for seed in range(50):
        x, odometry, ranges = corridor(seed)
        p, w = particle_filter(odometry, ranges, n, seed=seed)[-1]
        good += abs(p @ w - x[-1]) < 0.5
    print(f"{n:5d} particles: right side at 15 s in {good} of 50 drives")
