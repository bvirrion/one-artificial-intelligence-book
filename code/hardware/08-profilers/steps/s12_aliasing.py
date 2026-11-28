"""A program in step with the sampler: every millisecond of the clock it flushes for the first
0.3 ms and computes for the rest. A sampler that wakes on the same millisecond grid, then one
that wakes at a random point of each millisecond; and the true share, from the stopwatch."""
import sys
import time

from sampler import Sampler

PERIOD, SHARE = 1e-3, 0.3
spent = {"flush": 0.0, "compute": 0.0}


def flush(until):
    while time.perf_counter() < until:
        pass


def compute(until):
    while time.perf_counter() < until:
        pass


def periodic(seconds=1.0):
    end = time.perf_counter() + seconds
    while (now := time.perf_counter()) < end:
        tick = now // PERIOD * PERIOD
        work, until = (flush, tick + SHARE * PERIOD) if now - tick < SHARE * PERIOD \
            else (compute, tick + PERIOD)
        work(until)
        spent[work.__name__] += time.perf_counter() - now


class Ticking(Sampler):
    """Wakes on the clock's millisecond grid, plus a random offset of up to `jitter` periods."""

    def wait(self):
        now = time.perf_counter()
        offset = self.jitter * self.period * self.rng.random()
        wake = (now // self.period + 1) * self.period + offset
        time.sleep(max(0.0, wake - now))


if __name__ == "__main__":
    sys.setswitchinterval(1e-4)
    for name, jitter in (("on the grid", 0.0), ("random phase", 1.0)):
        with Ticking(period=PERIOD, jitter=jitter) as sampler:
            periodic()
        counts = sampler.flat(inside="periodic")
        total = counts["flush"] + counts["compute"]
        print(f"sampler {name:12s}: flush {counts['flush'] / total:6.1%} of {total} samples")
    print(f"stopwatch: flush {spent['flush'] / (spent['flush'] + spent['compute']):6.1%}")
