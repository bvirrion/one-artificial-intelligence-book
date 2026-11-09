import heapq
import random
from collections import deque

import numpy as np

SLOTS, QUEUE = 8, 100  # 8 slots of 0.3 to 0.5 s a request: 20 a second; 100 may wait
RATE, GIVE_UP, RETRIES = 16.0, 1.0, 3  # 80 % of that; a client waits 1 s, retries 3 times
STALL, SECONDS = (60.0, 61.0), 600.0  # the engine stops for one second at 60 s; ten minutes


def simulate(retries=RETRIES, cut=None, budget=None, breaker=False, deadline=False, seed=1):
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
    queue, free, waiting, born = deque(), SLOTS, {}, {}  # born[a]: when it was sent
    sent, good, wasted = (np.zeros(int(SECONDS)) for _ in range(3))
    firsts, again, seen, shut = deque(), deque(), deque(), [-1.0]  # recent sends; the breaker

    def retry(a, now):  # the client retries after a jittered backoff, if its budget lets it
        for q in (firsts, again):
            while q and q[0] < now - 10.0:
                q.popleft()
        if a[1] > retries or (budget is not None and len(again) >= budget * len(firsts)):
            return
        again.append(now)
        at(now + rng.uniform(0.0, 0.5 * 2 ** a[1]), "send", (a[0], a[1] + 1))

    def outcome(ok, now):  # the router's view of the last second: over half failed, it opens
        seen.append((now, ok))
        while seen and seen[0][0] < now - 1.0:
            seen.popleft()
        if breaker and len(seen) >= 10 and 2 * sum(not o for _, o in seen) > len(seen):
            shut[0] = now + 2.0  # for 2 s every attempt is refused at once
            seen.clear()

    def start(now):  # free slots take the oldest attempts; a stall delays what it overlaps
        nonlocal free
        while queue and free:
            a = queue.popleft()
            if deadline and (not waiting[a] or born[a] + GIVE_UP - now < 0.5):  # too late
                continue
            free -= 1
            s = max(now, STALL[1]) if STALL[0] <= now < STALL[1] else now
            d = rng.uniform(0.3, 0.5)
            at(s + d + (STALL[1] - STALL[0] if s < STALL[0] < s + d else 0.0), "done", a)

    while events and (event := heapq.heappop(events))[0] < SECONDS:
        now, _, kind, a = event
        sec = int(now)
        if kind == "send":
            sent[sec] += 1
            if a[1] == 1:
                firsts.append(now)
            if len(queue) >= QUEUE or now < shut[0]:  # refused at once
                retry(a, now)
                continue
            waiting[a], born[a] = True, now
            queue.append(a)
            at(now + GIVE_UP, "give up", a)
            start(now)
        elif kind == "give up" and waiting.get(a):
            waiting[a] = False
            outcome(False, now)
            retry(a, now)
        elif kind == "done":
            free += 1
            good[sec] += waiting[a] is True  # answered while its client waited
            if waiting[a]:
                outcome(True, now)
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
    for name, deadline in (("jittered backoff", False), ("and deadlines", True)):
        sent, good, wasted = simulate(deadline=deadline)
        report(name, sent, good, wasted)
        print(f"{'':22} attempts computed for a client who had gone: {wasted.sum():,.0f}")
