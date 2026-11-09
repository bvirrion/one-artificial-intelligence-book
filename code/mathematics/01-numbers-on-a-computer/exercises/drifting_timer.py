"""The weekend problem: a clock that adds 0.1 s in float32. Prints the table and the drift the solutions quote."""
import numpy as np

TICK = np.float32(0.1)
HOURS_100 = 3_600_000


def clock(ticks):
    """The clock's reading after 1, 2, ..., ticks ticks."""
    return np.cumsum(np.full(ticks, TICK))


def readings_long(hours):
    return clock(hours * 36_000)[-1]


def step_table(first=14, last=22):
    """For each interval [2**j, 2**(j+1)): the gap and what one tick really adds."""
    rows = []
    for j in range(first, last):
        x = np.float32(2.0**j)
        rows.append((j, float(np.spacing(x)), float(x + TICK - x)))
    return rows


def estimate(seconds, first=-30):
    """Drift if the clock were exact up to each power of two and then ran at step/0.1 of true speed."""
    drift, true_at = 0.0, 0.0
    for j in range(first, 22):
        x = np.float32(2.0**j)
        step = float(x + TICK - x)
        width = 2.0**j  # clock seconds in this interval
        ticks = width / step if step else float("inf")
        if true_at + ticks * 0.1 >= seconds:
            return drift + (seconds - true_at) * (step / 0.1 - 1)
        drift += width - ticks * 0.1
        true_at += ticks * 0.1
    return drift


if __name__ == "__main__":
    print("stored 0.1 as integer * 2**-27:", int(np.round(float(TICK) * 2**27)), "error", float(TICK) - 0.1)
    for j, gap, step in step_table():
        print(f"[2**{j}, 2**{j + 1}) gap {gap:.8f} step {step:.8f} rate {step / 0.1:.6f}")
    readings = clock(HOURS_100)
    print("after 100 hours, clock reads", readings[-1], "true 360000, drift", float(readings[-1]) - 360000.0)
    print("estimate", estimate(360000.0))
    print("drift in float64 clock", np.cumsum(np.full(HOURS_100, 0.1))[-1] - 360000.0)
    print("n / 10 in float64:", 3_600_000 / 10, "n * 0.1:", 3_600_000 * 0.1, "n*float32(0.1) in float32:",
          np.float32(3_600_000) * TICK)
    for hours in (1, 8, 24, 50, 100, 150, 200):
        print(f"drift after {hours} h: {float(readings_long(hours)) - hours * 3600.0:.2f}")
    long_clock = clock(40_000_000)
    stuck = np.nonzero(long_clock[1:] == long_clock[:-1])[0]
    print("first stuck after tick", stuck[0] + 2, "reading", long_clock[stuck[0] + 1],
          "days of true time", (stuck[0] + 2) * 0.1 / 86400, "days on clock", float(long_clock[stuck[0] + 1]) / 86400)
    print("reading at end", long_clock[-1])
