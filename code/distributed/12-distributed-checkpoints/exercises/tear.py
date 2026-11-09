"""Weekend problem: the probability that a machine fails during a save of N shards, by formula and by simulation."""
import math

import numpy as np

YEAR = 365 * 24 * 3600
M, T, EVERY = 5 * YEAR, 60.0, 3600.0  # each machine's mean time between failures, the save's duration, the interval


def tear(n, t=T, m=M):
    """At least one of n machines, failing at random at rate 1/m, fails during a window of t seconds."""
    return 1 - math.exp(-n * t / m)


def simulate(n, trials, seed=0, t=T, m=M):
    """The same, counted: draw each machine's next failure (memoryless, so from the save's start) and look."""
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(trials // 1000):
        first = rng.exponential(m, size=(1000, n)).min(axis=1)
        hits += int((first < t).sum())
    return hits / trials


def lost_work(t=T, every=EVERY):
    """Expected seconds of work a failure costs, saves of t seconds starting every `every` seconds, with a marker: a
    failure at x seconds after a save starts loses x, or every + x if it lands in the save (x < t), which tore it."""
    return every / 2 + t


def lost_work_simulated(trials, seed=1, t=T, every=EVERY):
    x = np.random.default_rng(seed).uniform(0, every, trials)
    return float(np.where(x < t, every + x, x).mean())


def failures_per_month(n, m=M):
    return n * 30 * 24 * 3600 / m


def keep_for(q, target):
    """How many checkpoints to keep so that all of them are unreadable with probability below target."""
    return math.ceil(math.log(target) / math.log(q))


if __name__ == "__main__":
    print(f"one machine fails once in {M / YEAR:.0f} years on average; a save takes {T:.0f} s")
    for n in (1_000, 4_000, 16_000, 64_000):
        print(f"N = {n:6,}: formula {tear(n):.4f}, simulated {simulate(n, 20_000):.4f} (20,000 saves)")
    simulated = lost_work_simulated(10**6)
    print(f"work lost per failure: formula {lost_work() / 60:.1f} min, simulated {simulated / 60:.1f} min")
    for n in (16_000, 64_000):
        f = failures_per_month(n)
        print(f"N = {n:6,}: {f:,.0f} failures a month, of which {f * T / EVERY:.1f} land in a save")
    for q in (1e-2, 1e-3):
        print(f"each checkpoint unreadable with probability {q:g}: keep {keep_for(q, 1e-9)} for 1e-9")
