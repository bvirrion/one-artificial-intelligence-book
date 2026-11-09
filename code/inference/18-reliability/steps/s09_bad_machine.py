import heapq
import random
from collections import deque

import numpy as np

WORKERS, SLOTS, RATE, SECONDS = 4, 4, 40.0, 300.0  # 4 workers of 4 slots; half their capacity
SLOW = (1.0, 1.0, 1.0, 2.0)  # worker 3 is a bad machine: everything takes it twice as long
EJECT = 1.5  # out when its p99 passes 1.5 times the median of the workers' p99s


def simulate(eject=False, seed=9):  # eject: every 10 s, drop a worker whose p99 is far out
    rng, events, n = random.Random(seed), [], 0

    def at(t, kind, data):
        nonlocal n
        n += 1
        heapq.heappush(events, (t, n, kind, data))

    t, req = 0.0, 0
    while (t := t + rng.expovariate(RATE)) < SECONDS:
        at(t, "arrive", req)
        req += 1
    for check in np.arange(10.0, SECONDS, 10.0):
        at(check, "check", None)
    queues, free, load = [deque() for _ in range(WORKERS)], [SLOTS] * WORKERS, [0] * WORKERS
    arrival, done, where, healthy = {}, {}, {}, set(range(WORKERS))

    def start(w, now):
        while queues[w] and free[w]:
            r, free[w] = queues[w].popleft(), free[w] - 1
            at(now + rng.lognormvariate(np.log(0.2), 0.25) * SLOW[w], "done", (r, w))

    while events:
        now, _, kind, data = heapq.heappop(events)
        if kind == "arrive":  # to the healthy worker holding the fewest, as in chapter 14
            w = min(healthy, key=lambda k: load[k])
            arrival[data], where[data], load[w] = now, w, load[w] + 1
            queues[w].append(data)
            start(w, now)
        elif kind == "done":
            r, w = data
            done[r], free[w], load[w] = now, free[w] + 1, load[w] - 1
            start(w, now)
        elif eject and len(healthy) > 3:  # a check: each worker's p99 over the last 10 s
            p99 = {w: np.percentile([done[r] - arrival[r] for r in done if where[r] == w
                                     and done[r] > now - 10.0], 99) for w in healthy}
            worst = max(p99, key=p99.get)
            if p99[worst] > EJECT * np.median(list(p99.values())):
                healthy.discard(worst)
                print(f"  {now:.0f} s: worker {worst} out, p99 {1000 * p99[worst]:.0f} ms")
    return {r: (done[r] - arrival[r], where[r]) for r in done}


def report(got):
    lat = np.array([v[0] for v in got.values()]) * 1000
    print(f"  fleet: {len(lat)} requests, mean {lat.mean():.0f} ms, "
          f"p50 {np.median(lat):.0f} ms, p99 {np.percentile(lat, 99):.0f} ms")
    for w in range(WORKERS):
        mine = np.array([v[0] for v in got.values() if v[1] == w]) * 1000
        print(f"  worker {w}: {len(mine):5} requests, mean {mine.mean():4.0f} ms, "
              f"p99 {np.percentile(mine, 99):4.0f} ms")


if __name__ == "__main__":
    print("one worker of four twice as slow:")
    report(simulate())
    print("with outlier ejection:")
    report(simulate(eject=True))
