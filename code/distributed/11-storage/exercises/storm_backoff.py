"""Exercise 4: the restart storm of s10, with each failed rank waiting a random time before it retries."""
import heapq
import itertools
from collections import deque

import numpy as np

OPEN_S, RESTART_S = 0.0002, 1.0


def restart(clients, opens, timeout, backoff, horizon=120.0, seed=0):
    """As s10's restart, all ranks at once; after its k-th failure a rank waits RESTART_S plus a uniform random time in
    [0, backoff * 2**(k-1)] seconds (backoff 0: s10's fixed restart). Returns (ranks done, restarts, seconds to the
    last rank done or None)."""
    rng, order, events = np.random.default_rng(seed), itertools.count(), []
    attempt, opened, done, last = [0] * clients, [0] * clients, [False] * clients, None
    for c in range(clients):
        heapq.heappush(events, (0.0, next(order), "open", c, 0))
        heapq.heappush(events, (timeout, next(order), "deadline", c, 0))
    queue, busy, restarts = deque(), False, 0
    while events:
        t, _, kind, c, a = heapq.heappop(events)
        if t > horizon:
            break
        if kind == "open":
            queue.append((c, a))
        elif kind == "served":
            busy = False
            if a == attempt[c] and not done[c]:
                opened[c] += 1
                if opened[c] == opens:
                    done[c], last = True, t
                else:
                    heapq.heappush(events, (t, next(order), "open", c, a))
        elif kind == "deadline" and a == attempt[c] and not done[c]:
            restarts, attempt[c], opened[c] = restarts + 1, a + 1, 0
            wait = RESTART_S + (rng.uniform(0, backoff * 2**a) if backoff else 0.0)
            heapq.heappush(events, (t + wait, next(order), "open", c, a + 1))
            heapq.heappush(events, (t + wait + timeout, next(order), "deadline", c, a + 1))
        if queue and not busy:
            c2, a2 = queue.popleft()
            heapq.heappush(events, (t + OPEN_S, next(order), "served", c2, a2))
            busy = True
    return sum(done), restarts, last if all(done) else None


print("1,000 ranks, 50 opens each, 0.2 ms per open, 8 s timeout, all at once; 120 s simulated")
print("backoff, s   ranks done   restarts   last rank done at, s")
for backoff in (0.0, 1.0, 4.0, 16.0):
    done, restarts, last = restart(1000, 50, 8.0, backoff)
    print(f"{backoff:10.0f}   {done:10,d}   {restarts:8,d}   {'never' if last is None else f'{last:.1f}':>20s}")
