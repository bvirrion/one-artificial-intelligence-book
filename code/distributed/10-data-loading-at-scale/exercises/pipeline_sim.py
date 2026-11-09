"""Weekend problem: a seeded simulation of n readers feeding a training loop through a queue of `depth` batches.

A reader fetches a batch (BASE ms, and with probability P_SLOW a further SLOW ms), waits while the queue is full, puts
the batch, and starts the next fetch. The loop takes a batch, waiting while the queue is empty, and trains for STEP ms.
Times are in milliseconds of simulated time: nothing sleeps.
"""
import heapq
import sys
from collections import deque

import numpy as np

STEP, BASE, SLOW, P_SLOW, BATCHES = 10.0, 15.0, 200.0, 0.05, 20_000


def simulate(readers, depth, seed=0):
    """Stall fraction of the loop; mean batches in the queue; batches per ms; mean ms a batch waits in the queue."""
    rng = np.random.default_rng(seed)

    def fetch_time():
        return BASE + (SLOW if rng.random() < P_SLOW else 0.0)

    events = [(fetch_time(), r) for r in range(readers)]  # (time a reader's fetch ends, reader)
    heapq.heapify(events)
    waiting, blocked = deque(), deque()  # times batches entered the queue; readers holding a batch, queue full
    now = loop_free = stalled = area = in_queue_time = 0.0
    last, taken = 0.0, 0

    def advance(t):
        nonlocal now, area, last
        area += len(waiting) * (t - last)
        now = last = t

    while taken < BATCHES:
        t_reader = events[0][0] if events else float("inf")
        if waiting and loop_free <= t_reader:  # the loop takes a batch before the next fetch ends
            advance(max(loop_free, now))
            in_queue_time += now - waiting.popleft()
            taken += 1
            loop_free = now + STEP
            if blocked:  # a reader that held a batch puts it now and starts its next fetch
                waiting.append(now)
                heapq.heappush(events, (now + fetch_time(), blocked.popleft()))
            continue
        t, r = heapq.heappop(events)
        advance(t)
        if not waiting and loop_free < t:  # the loop has been waiting for this batch
            stalled += t - loop_free
            loop_free = t
        if len(waiting) < depth:
            waiting.append(t)
            heapq.heappush(events, (t + fetch_time(), r))
        else:
            blocked.append(r)
    return stalled / now, area / now, taken / now, in_queue_time / taken


def main(readers_list=(2, 3, 4), depths=(1, 2, 4, 8, 16, 32)):
    mean = BASE + P_SLOW * SLOW
    print(f"step {STEP:.0f} ms; fetch {BASE:.0f} ms, {SLOW:.0f} ms more with probability {P_SLOW}: mean {mean:.1f} ms; "
          f"{BATCHES:,d} batches")
    print("readers   depth   stall   in queue   rate x wait   (Little's law: the last two agree)")
    for readers in readers_list:
        for depth in depths:
            stall, queued, rate, wait = simulate(readers, depth)
            print(f"{readers:7d}   {depth:5d}   {stall:5.1%}   {queued:8.2f}   {rate * wait:11.2f}")


if __name__ == "__main__":
    main(*(tuple(int(x) for x in a.split(",")) for a in sys.argv[1:]))
