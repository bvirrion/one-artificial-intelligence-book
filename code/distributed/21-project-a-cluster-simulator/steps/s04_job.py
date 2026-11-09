"""Stage 3: a job that saves. A gang job needs all n machines for `work` hours; it works `period` hours, then saves
for `save` hours. Any failure stops it: the segment in progress is lost, a restart takes `restart` hours, and the job
goes on from its last save. Failures during a restart are absorbed. The overhead is wall time over work, minus 1."""
import random

from s01_events import Clock


def run(n, mean, work, period, save, restart, seed=0, rollback=True):
    clock = Clock()
    rngs = [random.Random(seed * 1_000_003 + i) for i in range(n)]
    for i in range(n):
        clock.at(rngs[i].expovariate(1 / mean), "fail", i, order=0)
    saved, start, epoch, running = 0.0, 0.0, 0, True
    clock.at(min(period, work) + save, "segment", epoch)
    while True:
        kind, data = clock.next()
        if kind == "fail":
            clock.at(clock.now + rngs[data].expovariate(1 / mean), "fail", data, order=0)
            if running:
                if not rollback:  # the mutant keeps the work done since the last save
                    saved = min(work, saved + clock.now - start)
                epoch, running = epoch + 1, False
                clock.at(clock.now + restart, "restarted", epoch)
        elif data != epoch:
            continue  # an event of a segment or restart that a failure has cancelled
        elif kind == "restarted":
            start, running = clock.now, True
            clock.at(clock.now + min(period, work - saved) + save, "segment", epoch)
        elif kind == "segment":
            saved += min(period, work - saved)
            if saved >= work - 1e-9:
                return clock.now / work - 1
            start = clock.now
            clock.at(clock.now + min(period, work - saved) + save, "segment", epoch)


if __name__ == "__main__":
    n, mean, save, restart, period = 1000, 1700.0, 1 / 6, 1 / 3, 1.0
    for rollback in (True, False):
        runs = [run(n, mean, 500.0, period, save, restart, seed, rollback) for seed in range(20)]
        print(f"rollback {rollback!s:5}: overhead {sum(runs) / len(runs):.3f} over 20 runs")
