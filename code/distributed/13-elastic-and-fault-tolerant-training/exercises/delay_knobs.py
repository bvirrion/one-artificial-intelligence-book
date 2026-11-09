"""Exercise 1: the simulation of steps/s08_delay.py with its knobs exposed; saves that take 90 s instead of 40."""
import numpy as np


def table(save_time=40.0, limits=(5, 10, 30, 60, 120, 300, 600, 1200, 1800), steps=30 * 24 * 3600):
    """(limit, false alarms a month, mean delay, hours lost) for each limit, drawn exactly as s08 draws them."""
    rng = np.random.default_rng(0)
    durations = rng.lognormal(0.0, 0.05, steps)
    durations[999::1_000] += save_time
    stalled = rng.random(steps) < 1e-3
    durations[stalled] += 5.0 * (1 + rng.pareto(1.5, stalled.sum()))
    rows = []
    for limit in limits:
        alarms = int((durations > limit).sum())
        delay = (limit + rng.random(10_000)).mean()
        rows.append((limit, alarms, delay, (alarms * 900.0 + 20 * (delay + 900.0)) / 3600))
    return rows


if __name__ == "__main__":
    for save_time in (40.0, 90.0):
        print(f"saves of {save_time:.0f} s")
        for limit, alarms, _, lost in table(save_time):
            print(f"  limit {limit:>4} s: {alarms:>6,} false alarms, {lost:7.1f} hours lost a month")
