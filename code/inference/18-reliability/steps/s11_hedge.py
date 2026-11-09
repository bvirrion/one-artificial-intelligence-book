import heapq
import random
from collections import deque

import numpy as np

WORKERS, SLOTS, RATE, SECONDS = 4, 4, 40.0, 300.0  # 4 workers of 4 slots; half their capacity
HICCUP = 0.02  # one request in 50 meets a pause of its worker and takes 1 s more


def simulate(hedge=None, seed=11):  # hedge: after this long with no answer, a copy elsewhere
    rng, events, n = random.Random(seed), [], 0

    def at(t, kind, data):
        nonlocal n
        n += 1
        heapq.heappush(events, (t, n, kind, data))

    t, req = 0.0, 0
    while (t := t + rng.expovariate(RATE)) < SECONDS:
        at(t, "arrive", req)
        if hedge is not None:
            at(t + hedge, "hedge", req)
        req += 1
    queues, free, load = [deque() for _ in range(WORKERS)], [SLOTS] * WORKERS, [0] * WORKERS
    arrival, done, where, work = {}, {}, {}, [0.0, 0.0]  # slot-seconds: all, and the copies'

    def start(w, now):
        while queues[w] and free[w]:
            (r, copy), free[w] = queues[w].popleft(), free[w] - 1
            d = rng.lognormvariate(np.log(0.2), 0.25) + 1.0 * (rng.random() < HICCUP)
            work[0], work[1] = work[0] + d, work[1] + d * copy
            at(now + d, "done", (r, w))

    def send(r, w, now, copy):
        load[w] += 1
        queues[w].append((r, copy))
        start(w, now)

    while events:
        now, _, kind, data = heapq.heappop(events)
        if kind == "arrive":  # to the worker holding the fewest, as in chapter 14
            w = min(range(WORKERS), key=lambda k: load[k])
            arrival[data], where[data] = now, w
            send(data, w, now, 0)
        elif kind == "hedge" and data not in done:  # no answer yet: a copy to another worker
            others = [k for k in range(WORKERS) if k != where[data]]
            send(data, min(others, key=lambda k: load[k]), now, 1)
        elif kind == "done":
            r, w = data
            done.setdefault(r, now)  # the first answer counts; a later copy is wasted work
            free[w], load[w] = free[w] + 1, load[w] - 1
            start(w, now)
    return np.array([done[r] - arrival[r] for r in done]) * 1000, work


if __name__ == "__main__":
    plain, work = simulate()
    p95 = np.percentile(plain, 95)
    print(f"no hedging: p50 {np.median(plain):.0f} ms, p95 {p95:.0f} ms, "
          f"p99 {np.percentile(plain, 99):.0f} ms")
    for after in (p95, np.percentile(plain, 50)):
        lat, work = simulate(hedge=after / 1000)
        share = work[1] / work[0]
        print(f"a copy after {after:.0f} ms: p50 {np.median(lat):.0f} ms, "
              f"p99 {np.percentile(lat, 99):.0f} ms; copies {share:.1%} of the work")
