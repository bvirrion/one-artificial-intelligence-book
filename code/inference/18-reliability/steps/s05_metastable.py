import heapq
import random
from collections import deque

import numpy as np

SLOTS, QUEUE = 8, 100  # 8 slots of 0.3 to 0.5 s a request: 20 a second; 100 may wait
RATE, GIVE_UP, RETRIES = 16.0, 1.0, 3  # 80 % of that; a client waits 1 s, retries 3 times
STALL, SECONDS = (60.0, 61.0), 600.0  # the engine stops for one second at 60 s; ten minutes


def simulate(retries=RETRIES, cut=None, seed=1):  # cut: a span of time with no new requests
    rng, events, n = random.Random(seed), [], 0

    def at(t, kind, a):  # an event: an attempt sent, its client giving up, its slot finishing
        nonlocal n
        n += 1
        heapq.heappush(events, (t, n, kind, a))

    t, req = 0.0, 0
    while (t := t + rng.expovariate(RATE)) < SECONDS:
        if not (cut and cut[0] <= t < cut[1]):
            at(t, "send", (req, 1))  # an attempt: (its request, its number)
            req += 1
    queue, free, waiting = deque(), SLOTS, {}  # waiting[a]: True while its client still waits
    sent, good, wasted = (np.zeros(int(SECONDS)) for _ in range(3))

    def retry(a, now):  # the client tries again
        if a[1] <= retries:
            at(now, "send", (a[0], a[1] + 1))

    def start(now):  # free slots take the oldest attempts; a stall delays what it overlaps
        nonlocal free
        while queue and free:
            a, free = queue.popleft(), free - 1
            s = max(now, STALL[1]) if STALL[0] <= now < STALL[1] else now
            d = rng.uniform(0.3, 0.5)
            at(s + d + (STALL[1] - STALL[0] if s < STALL[0] < s + d else 0.0), "done", a)

    while events and (event := heapq.heappop(events))[0] < SECONDS:
        now, _, kind, a = event
        sec = int(now)
        if kind == "send":
            sent[sec] += 1
            if len(queue) >= QUEUE:  # refused at once
                retry(a, now)
                continue
            waiting[a] = True
            queue.append(a)
            at(now + GIVE_UP, "give up", a)
            start(now)
        elif kind == "give up" and waiting.get(a):
            waiting[a] = False
            retry(a, now)
        elif kind == "done":
            free += 1
            good[sec] += waiting[a] is True  # answered while its client waited
            wasted[sec] += waiting[a] is False  # computed for nobody
            waiting[a] = None
            start(now)
    return sent, good, wasted


def report(name, sent, good, wasted):  # answered in time a second, minute by minute
    ok = [s for s in range(int(STALL[1]), int(SECONDS) - 10)
          if good[s:s + 10].mean() >= 0.9 * RATE]
    when = f"{ok[0] - STALL[1]:.0f} s after" if ok else "never"
    minutes = " ".join(f"{good[m:m + 60].mean():4.1f}" for m in range(0, int(SECONDS), 60))
    print(f"{name:22} {minutes}  {sent[61:].mean():4.1f}  {when}")


if __name__ == "__main__":
    print(f"{'':22} {'answered in time a second, minute by minute':49}  sent  recovered")
    report("clients do not retry", *simulate(retries=0))
    report("clients retry 3 times", *simulate())
    report("and 20 s with no load", *simulate(cut=(300.0, 320.0)))
