"""Weekend problem: the overnight batch. N requests to a hosted model whose calls take about T seconds, a limit of
R requests a second (a token bucket of a minute's capacity), and a share of random refusals. W workers each send
one request at a time; a refused request waits a backoff with full jitter and tries again, at most 3 retries.
The model is a STAND-IN: the simulation needs only how long each call takes and whether it is refused."""
import heapq
import math
import random

from lab.llm import APIError, RateLimitedBackend, Request, SimClock, StandInBackend

N, T, R, P = 50_000, 1.5, 10.0, 0.03  # requests, mean latency (s), limit (a second), random refusals
KNOBS = {"seed": 7, "latency": "exponential, mean 1.5 s", "refusals": P}
print("part I: at the limit", f"{N / R:.0f} s;", f"one worker about {N * T:.0f} s")
NIGHT = 8 * 3600
print(f"part II: fewest workers for the night {math.ceil(N * T / NIGHT)}; "
      f"Little's law, workers to reach the limit W = R * T = {R * T:.0f}")
print(f"part III: lost at 3 retries if refusals are independent: N * P^4 = {N * P**4:.4f}")


def job(workers, seed=7, n=N, p=P):
    clock, rng = SimClock(), random.Random(seed)
    model = StandInBackend(lambda req, r: "ok", KNOBS)
    server = RateLimitedBackend(model, rpm=60 * R, clock=clock)
    queue = list(range(n))[::-1]
    events = [(0.0, w, queue.pop(), 0) for w in range(workers)]
    heapq.heapify(events)
    done = lost = refused = 0
    end = 0.0
    while events:
        t, w, i, attempt = heapq.heappop(events)
        clock.t = t
        try:
            if rng.random() < p:
                raise APIError(429, "busy")
            server.complete(Request([{"role": "user", "content": f"job {i}"}], 16))
            t, done = t + rng.expovariate(1 / T), done + 1
        except APIError as e:
            refused += 1
            if attempt < 3:
                wait = max(min(8.0, 0.5 * 2**attempt) * rng.random(), e.retry_after or 0.0)
                heapq.heappush(events, (t + wait, w, i, attempt + 1))
                continue
            lost += 1
        end = max(end, t)
        if queue:
            heapq.heappush(events, (t, w, queue.pop(), 0))
    return done, lost, refused, end


print("part IV: the job, simulated; STAND-IN model,", KNOBS)
for w in (3, 8, 15, 16, 20, 30):
    done, lost, refused, end = job(w)
    print(f"  {w:2} workers: done {done}, lost {lost}, refused {refused}, end {end:6.0f} s, "
          f"{done / end:5.2f}/s")
