import heapq
import itertools
from collections import deque

import numpy as np

OPEN_S, RESTART_S = 0.0002, 1.0  # the metadata server answers one open in 0.2 ms; a restart takes 1 s


def restart(clients, opens, timeout, stagger=0.0, horizon=60.0, seed=0):
    """Simulate `clients` ranks restarting at once (or spread over `stagger` seconds), each opening `opens` files one
    after the other through one metadata server, and restarting again if it is not done within `timeout` seconds.
    Returns (ranks done by `horizon`, restarts, opens served, opens served for an attempt already abandoned)."""
    start = np.random.default_rng(seed).uniform(0, stagger, clients) if stagger else np.zeros(clients)
    order, events = itertools.count(), []
    attempt, opened, done = [0] * clients, [0] * clients, [False] * clients
    for c in range(clients):
        heapq.heappush(events, (start[c], next(order), "open", c, 0))
        heapq.heappush(events, (start[c] + timeout, next(order), "deadline", c, 0))
    queue, busy = deque(), False
    restarts = served = wasted = 0
    while events:
        t, _, kind, c, a = heapq.heappop(events)
        if t > horizon:
            break
        if kind == "open":
            queue.append((c, a))
        elif kind == "served":
            served, busy = served + 1, False
            if a != attempt[c] or done[c]:
                wasted += 1  # the rank gave up on this attempt: the server worked for nobody
            else:
                opened[c] += 1
                if opened[c] == opens:
                    done[c] = True
                else:
                    heapq.heappush(events, (t, next(order), "open", c, a))
        elif kind == "deadline" and a == attempt[c] and not done[c]:
            restarts, attempt[c], opened[c] = restarts + 1, a + 1, 0
            heapq.heappush(events, (t + RESTART_S, next(order), "open", c, a + 1))
            heapq.heappush(events, (t + RESTART_S + timeout, next(order), "deadline", c, a + 1))
        if queue and not busy:  # the metadata server takes the next open in line
            c2, a2 = queue.popleft()
            heapq.heappush(events, (t + OPEN_S, next(order), "served", c2, a2))
            busy = True
    return sum(done), restarts, served, wasted


print("simulated: one metadata server, 0.2 ms per open; 1,000 ranks restart, 50 opens each")
print("start, timeout                 ranks done in 60 s   restarts   opens served   for abandoned attempts")
for name, stagger, timeout in (("all at once, 8 s", 0.0, 8.0), ("all at once, 12 s", 0.0, 12.0),
                               ("spread over 20 s, 8 s", 20.0, 8.0)):
    done, restarts, served, wasted = restart(1000, 50, timeout, stagger)
    print(f"{name:29s}  {done:19,d}   {restarts:8,d}   {served:12,d}   {wasted:22,d}")
